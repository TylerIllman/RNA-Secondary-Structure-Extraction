import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import flax.linen as nn
import flax.serialization as ser
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict
from flax.training import train_state as flax_train_state

from ..utils.types import (
    PredBatch,
    PredictionRecord,
    SequenceRecord,
    StructurePredictionOutput,
    TrainBatch,
)


@dataclass
class ModelConfig:
    seed: int = 0
    learning_rate: float = 1e-3
    batch_size: int = 16
    epochs: int = 32
    MAX_N: int = 200


class BaseModel(ABC):
    """
    Self-contained JAX/Flax model wrapper.
    Subclasses only need to implement `forward` and `loss_fn`.
    Everything else (state, train, eval, save/load) lives here.
    """

    def __init__(self, cfg: ModelConfig, model_def: nn.Module):
        self.cfg = cfg
        self.rng = jax.random.PRNGKey(cfg.seed)

        self.model_def = model_def

        self.state: flax_train_state.TrainState | None = None

        # JIT-compiled pure helpers (bound after we know subclass methods)
        self._jit_update_step = None
        self._jit_eval_step = None

    # -------- subclass contracts --------
    @abstractmethod
    def forward(
        self, params: FrozenDict, batch: PredBatch | TrainBatch
    ) -> Dict[str, jnp.ndarray]:
        """Pure forward pass. Return any tensors you need for loss/metrics."""
        raise NotImplementedError

    @abstractmethod
    def loss_fn(
        self, params: FrozenDict, batch: TrainBatch
    ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        """Return (scalar_loss, metrics_dict)."""
        raise NotImplementedError

    @abstractmethod
    def predict_sec_struct(
        self, params: FrozenDict, batch: PredBatch
    ) -> StructurePredictionOutput:
        """Forward pass and optional postprocessing for secondary-structure extraction."""
        raise NotImplementedError

    # -------- initialisation --------
    def _init_params(self, rng: jax.Array, example_x: jnp.ndarray) -> FrozenDict:
        variables = self.model_def.init(rng, example_x)
        return variables["params"]

    def create_train_state(
        self, example_x: jnp.ndarray, tx: Optional[optax.GradientTransformation] = None
    ) -> flax_train_state.TrainState:
        """Initialise params + optimiser and store internally."""
        params = self._init_params(self.rng, example_x)

        if tx is None:
            tx = optax.adam(self.cfg.learning_rate)

        self.state = flax_train_state.TrainState.create(
            apply_fn=self.model_def.apply, params=params, tx=tx
        )

        # bind jitted functions now that subclass methods exist
        self._bind_jitted_helpers()
        return self.state

    def predict(self, x_batch: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Batched inference: x_batch has shape (B, ...)."""
        if self.state is None:
            raise RuntimeError("Call create_train_state() first.")
        return self.forward(self.state.params, {"x": x_batch})

    def predict_structures(
        self, seq_records: List[SequenceRecord]
    ) -> List[PredictionRecord]:
        """Full prediction + postprocessing returning PredictionRecord list."""
        if self.state is None:
            raise RuntimeError("Call create_train_state() before prediction.")

        preds: List[PredictionRecord] = []
        for rec in seq_records:
            if rec.one_hot is None:
                raise ValueError(
                    f"SequenceRecord '{rec.name}' is missing one_hot encoding."
                )
            batch: PredBatch = {"x": jnp.asarray(rec.one_hot, dtype=jnp.float32)}
            if rec.seq_int is not None:
                batch["seq_int"] = jnp.asarray(rec.seq_int, dtype=jnp.int32)

            outputs = self.predict_sec_struct(self.state.params, batch)
            raw_matrix = np.array(outputs.raw_model_output)
            processed_matrix = outputs.processed_model_output

            preds.append(
                PredictionRecord(
                    name=rec.name,
                    seq=rec.seq,
                    target_adj=rec.target_adj,
                    pred_matrix=raw_matrix,
                    processed_matrix=(
                        np.array(processed_matrix)
                        if processed_matrix is not None
                        else None
                    ),
                    seq_int=rec.seq_int,
                    one_hot=rec.one_hot,
                )
            )
        return preds

    def predict_one(self, x_single: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Single-example inference: wraps to (1, ...) then squeezes."""
        out = self.predict(x_single[None, ...])  # {"E": (1, N, N), ...}
        return {k: v[0] for k, v in out.items()}

    # -------- JIT helpers (pure, no `self` mutation inside) --------
    def _bind_jitted_helpers(self):
        if self.state is None:
            raise RuntimeError(
                "Model state is not initialised. Call `create_train_state()` first."
            )

        def _update_step(
            state: flax_train_state.TrainState, batch: TrainBatch, rng: jax.Array
        ):
            # rng is threaded so dropout (if any) can be added later
            def _loss(p):
                return self.loss_fn(p, batch)

            (loss, metrics), grads = jax.value_and_grad(_loss, has_aux=True)(
                state.params
            )

            new_state = state.apply_gradients(grads=grads)
            metrics = {"loss": loss, **metrics}
            return new_state, metrics

        def _eval_step(state: flax_train_state.TrainState, batch: TrainBatch):
            loss, metrics = self.loss_fn(state.params, batch)
            metrics = {"loss": loss, **metrics}
            return metrics

        self._jit_update_step = jax.jit(_update_step)
        self._jit_eval_step = jax.jit(_eval_step)

    # -------- core training primitives --------
    def update_step(self, batch: TrainBatch) -> Dict[str, jnp.ndarray]:
        if self.state is None or self._jit_update_step is None:
            raise RuntimeError(
                "Model state is not initialised. Call `create_train_state()` first."
            )

        self.rng, step_key = jax.random.split(self.rng)
        self.state, metrics = self._jit_update_step(self.state, batch, step_key)
        return metrics

    def eval_step(self, batch: TrainBatch) -> Dict[str, jnp.ndarray]:
        if self.state is None or self._jit_eval_step is None:
            raise RuntimeError(
                "Model state is not initialised. Call `create_train_state()` first."
            )

        return self._jit_eval_step(self.state, batch)

    # -------- user-facing training API --------
    def fit(
        self,
        train_data: List[TrainBatch],
        val_data: Optional[List[TrainBatch]] = None,
        early_stopping_patience: Optional[int] = None,
    ):
        """
        Train in-place. If state is None, we initialise from `example_x` or infer from the first batch.
        - train_data/val_data: lists of dicts with {'x': data, 'y': data}.
        - early_stopping_patience: stop after N epochs with no val_loss improvement.
        """
        # init if needed
        if self.state is None:
            example_x = train_data[0]["x"]  # use first entry as an example
            # Avoid baking batch size into parameter shapes
            if example_x.ndim > 2:
                example_x = example_x[0]
            self.create_train_state(example_x)

        best_val = jnp.inf
        patience_left = early_stopping_patience

        for epoch in range(self.cfg.epochs):
            # --- train epoch
            train_losses = []
            train_metric_lists: Dict[str, List[float]] = {}
            for batch in train_data:
                metrics = self.update_step(batch)
                train_losses.append(float(metrics["loss"]))
                for k, v in metrics.items():
                    if k == "loss":
                        continue
                    train_metric_lists.setdefault(k, []).append(float(v))
            train_loss = float(np.mean(train_losses))
            metric_means = {
                k: float(np.mean(vs))
                for k, vs in train_metric_lists.items()
                if len(vs) > 0
            }

            log = f"epoch {epoch+1}/{self.cfg.epochs}  train_loss={train_loss:.4f}"
            if "logZ_mean" in metric_means and "logW_t_mean" in metric_means:
                log += (
                    f", mean_logZ={metric_means['logZ_mean']}, "
                    f"mean_logW_ts={metric_means['logW_t_mean']}"
                )
            else:
                for k in sorted(metric_means):
                    log += f", {k}={metric_means[k]:.6f}"

            # --- validation
            if val_data is not None:
                val_losses = []
                for vb in val_data:
                    m = self.eval_step(vb)
                    val_losses.append(m["loss"])
                val_loss = float(jnp.mean(jnp.stack(val_losses)))
                log += f"  val_loss={val_loss:.4f}"

                # early stopping
                if early_stopping_patience is not None:
                    if val_loss + 1e-12 < float(best_val):
                        best_val = val_loss
                        patience_left = early_stopping_patience
                    else:
                        patience_left -= 1
                        if patience_left <= 0:
                            print(log + "  (early stop)")
                            break
            print(log)

    def evaluate(self, data: Iterable[TrainBatch]) -> Dict[str, float]:
        """Return mean metrics over data."""
        metrics_acc = {}
        count = 0
        for b in data:
            m = self.eval_step(b)
            for k, v in m.items():
                metrics_acc[k] = metrics_acc.get(k, 0.0) + float(v)
            count += 1
        return {k: v / max(count, 1) for k, v in metrics_acc.items()}

    # -------- checkpointing --------
    def save_state(self, path: str):
        """Save the full TrainState (params + opt state)."""
        assert self.state is not None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(ser.to_bytes(self.state))

    def load_state(self, path: str):
        """Load the full TrainState (params + opt state). Requires shape-compatible model_def."""
        # If state is not yet initialised, build a dummy one from a tiny example.
        if self.state is None:
            raise RuntimeError(
                "Call `create_train_state(example_x)` before load_state (we need shapes)."
            )
        with open(path, "rb") as f:
            self.state = ser.from_bytes(self.state, f.read())
