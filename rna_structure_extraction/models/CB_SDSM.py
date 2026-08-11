from dataclasses import dataclass
from typing import Dict

import jax
import jax.numpy as jnp
from flax.core import FrozenDict

from ..algorithms.sdsm_algos import iter_sk
from ..utils.data_handling import symmetrize
from ..utils.loss_utils import (
    class_balanced_binary_cross_entropy,
    l2_regularization,
    make_seq_len_mask_fn,
)
from ..utils.types import PredBatch, StructurePredictionOutput, TrainBatch
from .base import BaseModel, ModelConfig


@dataclass
class ClassBalancedSDSMConfig(ModelConfig):
    l2_lambda: float = 1e-4


class ClassBalancedSDSM(BaseModel):
    """Sinkhorn doubly-stochastic normalisation with class-balanced BCE loss.

    Pipeline (train and inference):
        W  →  symmetrize  →  softplus  →  Sinkhorn  →  probabilities

    softplus(W) = log(1 + exp(W)) maps raw logits to strictly positive scores
    (required for Sinkhorn) without bounding them first. Larger W → larger
    Sinkhorn weight → more probability mass. No hyperparameters needed.
    """

    def __init__(self, cfg: ClassBalancedSDSMConfig, model_def):
        super().__init__(cfg, model_def)
        self.cfg: ClassBalancedSDSMConfig = cfg

        self._apply_single = jax.jit(
            lambda p, xx: self.model_def.apply({"params": p}, xx)
        )
        self._apply_batch = jax.jit(jax.vmap(self._apply_single, in_axes=(None, 0)))

        self._seq_len_mask = make_seq_len_mask_fn(cfg.MAX_N)
        self._batch_seq_len_mask = jax.jit(jax.vmap(self._seq_len_mask))

        self._class_balanced_bce = class_balanced_binary_cross_entropy
        self._batch_class_balanced_bce = jax.jit(jax.vmap(self._class_balanced_bce))

        self._iter_sk_single = jax.jit(iter_sk)
        self._iter_sk_batch = jax.jit(
            jax.vmap(lambda score_mat: iter_sk(score_mat)[1], in_axes=0)
        )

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

    def W_to_SDSM(self, W: jnp.ndarray) -> jnp.ndarray:
        """symmetrize → softplus → Sinkhorn, batched or single."""
        if W.ndim == 3:
            pos_scores = jax.nn.softplus(jax.vmap(symmetrize)(W))
            sdsm_scores = self._iter_sk_batch(pos_scores)
        else:
            pos_scores = jax.nn.softplus(symmetrize(W))
            _, sdsm_scores = self._iter_sk_single(pos_scores)
        return jnp.clip(sdsm_scores, 1e-7, 1 - 1e-7)

    @staticmethod
    def postprocess_single(W: jnp.ndarray) -> jnp.ndarray:
        """symmetrize → softplus → Sinkhorn for a single matrix."""
        pos_scores = jax.nn.softplus(symmetrize(W))
        _, sdsm_scores = iter_sk(pos_scores)
        return jnp.clip(sdsm_scores, 1e-7, 1 - 1e-7)

    def postprocess_batch(self, Ws: jnp.ndarray) -> jnp.ndarray:
        return self.W_to_SDSM(Ws)

    # ---- loss -------------------------------------------------------------- #

    def loss_fn(self, params: FrozenDict, batch: TrainBatch):
        x, y = batch["x"], batch["y"]
        W = self.forward(params, {"x": x})["W"]
        DSMs = self.W_to_SDSM(W)

        if DSMs.ndim == 3:
            valid_masks = self._batch_seq_len_mask(x)
            per_example_loss, metrics = self._batch_class_balanced_bce(
                DSMs, y, valid_masks
            )
            data_loss = jnp.mean(per_example_loss)
            metric_dict = {
                "loss_data": data_loss,
                "pos_weight_mean": jnp.mean(metrics["pos_weight"]),
                "neg_weight_mean": jnp.mean(metrics["neg_weight"]),
            }
        else:
            valid_mask = self._seq_len_mask(x)
            data_loss, metrics = self._class_balanced_bce(DSMs, y, valid_mask)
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
SDSMConfig = ClassBalancedSDSMConfig
SDSMModel = ClassBalancedSDSM
