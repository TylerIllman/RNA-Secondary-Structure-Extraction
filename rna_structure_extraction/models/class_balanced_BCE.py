"""Sigmoid normalisation → class-balanced BCE (no SDSM / Sinkhorn step)."""

from dataclasses import dataclass
from typing import Dict

import jax
import jax.numpy as jnp
from flax.core import FrozenDict

from ..utils.data_handling import symmetrize
from ..utils.loss_utils import (
    class_balanced_binary_cross_entropy,
    l2_regularization,
    make_seq_len_mask_fn,
)
from ..utils.types import PredBatch, StructurePredictionOutput, TrainBatch
from .base import BaseModel, ModelConfig


@dataclass
class ClassBalancedBCEConfig(ModelConfig):
    l2_lambda: float = 1e-4


class ClassBalancedBCE(BaseModel):
    """Sigmoid normalisation → class-balanced BCE (no SDSM step)."""

    def __init__(self, cfg: ClassBalancedBCEConfig, model_def):
        super().__init__(cfg, model_def)
        self.cfg: ClassBalancedBCEConfig = cfg

        self._apply_single = jax.jit(
            lambda p, xx: self.model_def.apply({"params": p}, xx)
        )
        self._apply_batch = jax.jit(jax.vmap(self._apply_single, in_axes=(None, 0)))

        self._seq_len_mask = make_seq_len_mask_fn(cfg.MAX_N)
        self._batch_seq_len_mask = jax.jit(jax.vmap(self._seq_len_mask))

        self._class_balanced_bce = class_balanced_binary_cross_entropy
        self._batch_class_balanced_bce = jax.jit(jax.vmap(self._class_balanced_bce))
        self._batch_symmetrize = jax.jit(jax.vmap(symmetrize))

    # ---- forward ----------------------------------------------------------- #

    def forward(
        self, params: FrozenDict, batch: PredBatch | TrainBatch
    ) -> Dict[str, jnp.ndarray]:
        x = batch["x"]
        if x.ndim == 3:
            W = self._apply_batch(params, x)
        else:
            W = self._apply_single(params, x)
        return {"W": W}

    # ---- postprocessing ---------------------------------------------------- #

    @staticmethod
    def postprocess_single(W: jnp.ndarray) -> jnp.ndarray:
        """Sigmoid → symmetrise raw logits for downstream extraction."""
        return symmetrize(jax.nn.sigmoid(W))

    def postprocess_batch(self, Ws: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(self.postprocess_single)(Ws)

    # ---- loss -------------------------------------------------------------- #

    def loss_fn(self, params: FrozenDict, batch: TrainBatch):
        x, y = batch["x"], batch["y"]
        W = self.forward(params, {"x": x})["W"]

        if W.ndim == 3:
            probs = self._batch_symmetrize(jax.nn.sigmoid(W))
            valid_masks = self._batch_seq_len_mask(x)
            per_example_loss, metrics = self._batch_class_balanced_bce(
                probs, y, valid_masks
            )
            data_loss = jnp.mean(per_example_loss)
            metric_dict = {
                "loss_data": data_loss,
                "pos_weight_mean": jnp.mean(metrics["pos_weight"]),
                "neg_weight_mean": jnp.mean(metrics["neg_weight"]),
            }
        else:
            probs = symmetrize(jax.nn.sigmoid(W))
            valid_mask = self._seq_len_mask(x)
            data_loss, metrics = self._class_balanced_bce(probs, y, valid_mask)
            metric_dict = {
                "loss_data": data_loss,
                "pos_weight_mean": metrics["pos_weight"],
                "neg_weight_mean": metrics["neg_weight"],
            }

        l2 = l2_regularization(params, self.cfg.l2_lambda)
        loss = data_loss + l2

        return loss, {
            **metric_dict,
            "data_loss": data_loss,
            "l2": l2,
            "loss_total": loss,
        }

    # ---- predict_sec_struct ------------------------------------------------ #

    def predict_sec_struct(
        self, params: FrozenDict, batch: PredBatch
    ) -> StructurePredictionOutput:
        W = self.forward(params, batch)["W"]
        if W.ndim == 3:
            processed_matrix = self.postprocess_batch(W)
        else:
            processed_matrix = self.postprocess_single(W)
        return StructurePredictionOutput(
            raw_model_output=W,
            processed_model_output=processed_matrix,
        )


# Backward-compatible aliases.
CBBCEConfig = ClassBalancedBCEConfig
CBBCEModel = ClassBalancedBCE
