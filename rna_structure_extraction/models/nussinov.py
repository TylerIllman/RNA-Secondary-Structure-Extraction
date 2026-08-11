from dataclasses import dataclass
from typing import Dict

import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict

from ..algorithms.nussinov_algos import (
    log_energy_of_predicted_structure,
    make_jax_nussinov,
    preprocess_nussinov,
)
from ..models.base import BaseModel, ModelConfig
from ..utils.data_handling import symmetrize
from ..utils.types import PredBatch, StructurePredictionOutput, TrainBatch


@dataclass
class NussinovConfig(ModelConfig):
    per_nt_scale: float = 0.5
    min_hairpin: int = 0
    l2_lambda: float = 1e-4


class NussinovModel(BaseModel):
    def __init__(self, cfg: NussinovConfig, model_def):
        super().__init__(cfg, model_def)
        self.cfg: NussinovConfig = cfg

        # Build once, reuse every step
        # A single-sequence DP: (bp_w, unpaired_w) -> Z
        single_nuss = make_jax_nussinov(cfg.MAX_N, cfg.min_hairpin)

        self._nussinov_single = jax.jit(single_nuss)

        # Batched DP over leading dimension (B, N, N)
        # per_nt_scale is a scalar broadcast; keep as None so it's not vmapped.
        self._nussinov_batch = jax.jit(
            jax.vmap(self._nussinov_single, in_axes=(0, 0, None))
        )

        # Preprocess helpers (single & batch)
        self._preprocess_single = jax.jit(preprocess_nussinov)

        self._preprocess_batch = jax.jit(
            jax.vmap(self._preprocess_single, in_axes=(0, 0))
        )

        # Forward for a single example: (N,4) -> (N,N)
        self._apply_single = jax.jit(
            lambda p, xx: self.model_def.apply({"params": p}, xx)
        )
        # Batched forward: (B,N,4) -> (B,N,N)
        self._apply_batch = jax.jit(jax.vmap(self._apply_single, in_axes=(None, 0)))

    def create_train_state(
        self, example_x: jnp.ndarray, tx: optax.GradientTransformation | None = None
    ):
        """
        Override to add gradient clipping and NaN-zeroing for stability.
        """
        if tx is None:
            tx = optax.chain(
                optax.clip_by_global_norm(0.5),
                optax.zero_nans(),
                optax.adam(self.cfg.learning_rate),
            )
        return super().create_train_state(example_x, tx=tx)

    # ---- forward ----------------------------------------------------------- #
    def forward(
        self, params: FrozenDict, batch: PredBatch | TrainBatch
    ) -> Dict[str, jnp.ndarray]:
        x = batch["x"]
        if x.ndim == 3:
            E = self._apply_batch(params, x)
        else:
            E = self._apply_single(params, x)
        return {"E": E}

    # ---- loss -------------------------------------------------------------- #
    def loss_fn(self, params: FrozenDict, batch: TrainBatch):
        x, y, seq_int = batch["x"], batch["y"], batch["seq_int"]

        E = self.forward(params, {"x": x})["E"]

        s = self.cfg.per_nt_scale
        eps = jnp.array(1e-30, dtype=E.dtype)

        if E.ndim == 3:
            bp_w, unpaired_w = self._preprocess_batch(seq_int, E)
            Z = self._nussinov_batch(bp_w, unpaired_w, s)  # (B,)
            logZ = jnp.log(jnp.maximum(Z, 1e-12))  # (B,)

            logW_t = jax.vmap(log_energy_of_predicted_structure, in_axes=(0, 0, None))(
                y, E, s
            )  # (B,)

            data_loss = jnp.mean(logZ - logW_t)
        else:
            bp_w, unpaired_w = self._preprocess_single(seq_int, E)
            Z = self._nussinov_single(bp_w, unpaired_w, s)
            logZ = jnp.log(jnp.maximum(Z, eps))

            logW_t = log_energy_of_predicted_structure(y, E, s)
            data_loss = -(logW_t - logZ)

        l2 = (
            self.cfg.l2_lambda
            * sum(jnp.sum(p**2) for p in jax.tree_util.tree_leaves(params))
            if self.cfg.l2_lambda
            else 0.0
        )

        loss = data_loss + l2

        return loss, {
            "loss_data": data_loss,
            "logZ_mean": jnp.mean(logZ),
            "l2": l2,
            "logW_t_mean": jnp.mean(logW_t),
        }

    # ---- predict_sec_struct --------------------------------------------------- #
    @staticmethod
    def postprocess_single(E: jnp.ndarray) -> jnp.ndarray:
        """
        Convert an energy matrix to a symmetric Boltzmann-weight matrix.

        Args:
            E: Raw energy matrix of shape (N, N).

        Returns:
            Symmetric weight matrix of shape (N, N).
        """

        w = jnp.exp(-E)
        w = symmetrize(w)
        return w

    def postprocess_batch(self, Es: jnp.ndarray) -> jnp.ndarray:
        """Vectorized `postprocess_single` over a batch of energy matrices."""
        return jax.vmap(self.postprocess_single, in_axes=0)(Es)

    def predict_sec_struct(
        self, params: FrozenDict, batch: PredBatch
    ) -> StructurePredictionOutput:
        """
        Run forward pass and convert raw energies to extraction-ready weights.

        Args:
            params: Model parameters.
            batch: Prediction batch containing `"x"` and optional `"seq_int"`.

        Returns:
            Standardized structure output with raw model energies and
            post-processed symmetric Boltzmann weights.
        """
        raw_matrix = self.forward(params, batch)["E"]
        if raw_matrix.ndim == 3:
            post_processed_matrix = self.postprocess_batch(raw_matrix)
        else:
            post_processed_matrix = self.postprocess_single(raw_matrix)

        return StructurePredictionOutput(
            raw_model_output=raw_matrix,
            processed_model_output=post_processed_matrix,
        )
