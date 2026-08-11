# RNA Structure Extraction

A JAX/Flax research codebase for training RNA secondary-structure scoring models and
comparing the algorithms used to decode their output into base pairs.

The codebase separates two concerns that are usually entangled:

1. **Models** produce a real-valued `N × N` matrix scoring every candidate base pair.
2. **Extraction algorithms** decode that matrix into a discrete set of base pairs.

Because every model exposes the same standardised output, any model can be paired with
any extraction algorithm and scored under the same F1 metric.

## Models

Three models are implemented. They share the `BaseModel` training loop, the same MLP
architectures, and the same evaluation path; they differ only in how raw network output
is normalised and which loss is applied.

| Model                       | Class               | Normalisation           | Loss                    |
| --------------------------- | ------------------- | ----------------------- | ----------------------- |
| Nussinov partition function | `NussinovModel`     | none (raw energies `E`) | `log Z − log W(target)` |
| Class-balanced BCE          | `ClassBalancedBCE`  | sigmoid                 | class-balanced BCE      |
| Class-balanced BCE + SDSM   | `ClassBalancedSDSM` | softplus → Sinkhorn     | class-balanced BCE      |

### Nussinov partition function — `models/nussinov.py`

The network emits a pairwise **energy** matrix `E`. Training maximises the likelihood of
the reference structure under a Nussinov-style partition function computed by a
differentiable dynamic program (`algorithms/nussinov_algos.py`):

```
loss = log Z − log W(target)
```

where `W(target) = exp(−Σ target ⊙ E) · per_nt_scale^N` and `Z` sums that weight over all
structures the DP can reach. `per_nt_scale` (default `0.5`) applies one multiplicative
factor per unpaired nucleotide and two per pair, keeping `Z` in numerical range.
Training uses gradient clipping and NaN-zeroing (`optax.clip_by_global_norm(0.5)`,
`optax.zero_nans()`).

Inference postprocessing returns `symmetrise(exp(−E))` — a positive **Boltzmann weight**,
not a probability.

### Class-balanced BCE — `models/class_balanced_BCE.py`

```
W → sigmoid → symmetrise → class-balanced BCE
```

The baseline against which SDSM is measured. Postprocessing at inference is the same
sigmoid + symmetrisation, so the output is a symmetric matrix of pairing probabilities.

### Class-balanced BCE + SDSM — `models/CB_SDSM.py`

```
W → symmetrise → softplus → Sinkhorn → probabilities → class-balanced BCE
```

Identical to the BCE model in architecture, loss, and data; the **only** experimental
difference is the Sinkhorn doubly-stochastic normalisation step. `softplus` maps raw
logits to the strictly positive values Sinkhorn requires without bounding them first,
and introduces no hyperparameters. Sinkhorn runs for a fixed 100 iterations with a
convergence mask (`algorithms/sdsm_algos.py`), and output is clipped to
`[1e-7, 1 − 1e-7]`.

### Class balancing

`utils/loss_utils.py` implements effective-number class balancing. With
`β = (n−1)/n`, the positive and negative weights are `(1−β)/(1−β^count)`, which reduces
to roughly `1/count_pos` and `1/count_neg` — i.e. the loss becomes the sum of a mean over
paired positions and a mean over unpaired positions. This matters because base-pair
matrices are extremely sparse.

### Target convention

`preprocess_target_struc_energy` builds the target matrix as strict upper triangle, with
**the diagonal set to 1 for unpaired nucleotides**. The diagonal is a real training
signal, and the graph-matching extractor consumes it as the "stay unpaired" edge weight.
F1 is scored on the `k=1` upper triangle only, so the diagonal never inflates reported
scores.

## Installation

```bash
pip install -e .
```

Requires Python ≥ 3.10.

## Data format

Training data is CT (`.ct`) files. `load_ct_file` reads the header length, the sequence
column, and the pairing column, and skips malformed files with a warning. Sequences
longer than `MAX_N` are skipped; shorter ones are zero-padded to `MAX_N`.

Sequences must contain only `A`, `U`, `G`, `C` — `one_hot_encode` raises `KeyError` on
any other character, including `N` and `T`.

## Quickstart

```python
import jax.numpy as jnp

from rna_structure_extraction.models import (
    ClassBalancedSDSM,
    ClassBalancedSDSMConfig,
    SimpleMLPLinear,
)
from rna_structure_extraction.utils.data_handling import (
    prepare_training_target_structures,
)

cfg = ClassBalancedSDSMConfig(MAX_N=200, epochs=32, batch_size=16, learning_rate=1e-3)
model = ClassBalancedSDSM(cfg, SimpleMLPLinear(features=[1024, 512, 256], max_n=cfg.MAX_N))
model.create_train_state(jnp.ones((cfg.MAX_N, 4), jnp.float32))

train = prepare_training_target_structures("data/train_200n", cfg.MAX_N, batch_size=cfg.batch_size)
model.fit(train["batches"])

model.save_state("checkpoints/bce_sdsm.msgpack")
```

Swap in `ClassBalancedBCE` / `ClassBalancedBCEConfig`, or `NussinovModel` /
`NussinovConfig` (with `SimpleMLPTanh`), without changing anything else.

`load_state` requires a state of matching shape, so call `create_train_state` before it.

### Architectures

`SimpleMLPLinear` (raw output), `SimpleMLPTanh` (bounded, used for Nussinov energies),
and `SimpleMLPSigmoid`. All flatten the `(MAX_N, 4)` one-hot input, pass it through the
given hidden layers, and project to `MAX_N × MAX_N`.

## Extraction algorithms

All four take a symmetric matrix and a sequence, and return a symmetric binary adjacency
matrix.

| Name                                  | Module                         | Method                                                        |
| ------------------------------------- | ------------------------------ | ------------------------------------------------------------- |
| `graph_matching_structure_extraction` | `graph_matching_extraction.py` | maximum-weight matching with a dummy "unpaired" node per base |
| `nussinov_structure_extraction`       | `nussinov_extraction.py`       | Nussinov DP + traceback                                       |
| `rinalmo_structure_extraction`        | `rinalmo_extraction.py`        | threshold + greedy conflict resolution                        |
| `spot_rna_structure_extraction`       | `spotRNA_extraction.py`        | threshold + multiplet and lone-pair filtering                 |

### `sigmoid_required` — read this before benchmarking

`rinalmo_structure_extraction` defaults to `sigmoid_required=True` and
`spot_rna_structure_extraction` to `sigmoid_required=False`. **These defaults are correct
only for raw logits.** All three models in this repository emit something else:

- `ClassBalancedBCE` and `ClassBalancedSDSM` emit probabilities in `[0, 1]`. A second
  sigmoid compresses them to `[0.5, 0.731]`, putting ~89% of candidates above the 0.5
  threshold and destroying the ranking.
- `NussinovModel` emits `exp(−E) ∈ [0.37, 2.72]` for a `tanh` network — a weight, not a
  probability. Both thresholds are then cleared by essentially every candidate.

Pass `sigmoid_required=False` when decoding output from these models:

```python
from rna_structure_extraction.extraction_algorithms import (
    ExtractionMethod,
    graph_matching_structure_extraction,
    nussinov_structure_extraction,
    rinalmo_structure_extraction,
    spot_rna_structure_extraction,
)
from rna_structure_extraction.utils.extraction_eval import evaluate_extractions

methods = [
    ExtractionMethod("graph", graph_matching_structure_extraction),
    ExtractionMethod("nussinov", nussinov_structure_extraction),
    ExtractionMethod("rinalmo", rinalmo_structure_extraction, {"sigmoid_required": False}),
    ExtractionMethod("spot", spot_rna_structure_extraction, {"sigmoid_required": False}),
]

predictions = model.predict_structures(val_records)
df = evaluate_extractions(predictions, methods=methods, n_jobs=-1, backend="threading")
```

The default `sigmoid_required=True` **is** correct in
`build_archiveii_rinalmo_extraction_methods()`, because RiNALMo's stored `*_logits.npy`
files really are logits.

`evaluate_extractions` returns a DataFrame with `filename`, `mse`, and a `<name>_f1` /
`<name>_time` pair per method. If a method raises, that row's F1 is recorded as `NaN`
rather than aborting the run — check for NaN columns before trusting a mean.

## Statistical comparison

```python
import pandas as pd

from rna_structure_extraction.utils import (
    infer_method_columns,
    run_all_pairwise_tests,
    run_model_vs_model_tests,
    plot_pairwise_method_scatter_grid,
)

df = pd.read_csv("results/bce_sdsm.csv")
method_cols = infer_method_columns(df, suffix="f1")

# Extraction method vs extraction method, within one model.
pairwise = run_all_pairwise_tests(
    df, method_columns=method_cols, save_path="results/stats/pairwise.pdf"
)

plot_pairwise_method_scatter_grid(
    df, method_columns=method_cols, save_path="results/stats/scatter.pdf"
)

# Model vs model, holding the extraction method fixed (rows must be aligned).
run_model_vs_model_tests(df_a, df_b, method_columns=method_cols, both_directions=True)
```

`bootstrap_permutation_test` is a one-tailed win-count permutation test with a
Laplace-smoothed p-value, defaulting to 10,000 permutations. Pass `random_state` for
reproducible results.

## Notebooks

| Notebook                                       | Purpose                                                                    |
| ---------------------------------------------- | -------------------------------------------------------------------------- |
| `scripts/train_bce_only.ipynb`                 | Train + evaluate the class-balanced BCE model                              |
| `scripts/train_bce_sdsm.ipynb`                 | Train + evaluate the class-balanced BCE + SDSM model                       |
| `scripts/train_nussinov.ipynb`                 | Train + evaluate the Nussinov partition-function model                     |
| `scripts/eval_archiveii_rinalmo_outputs.ipynb` | Evaluate precomputed RiNALMo ArchiveII logits, one family folder at a time |

Each notebook sets `TRAIN_DIR` / `VAL_DIR` at the top and runs locally by default; a
commented block switches to Google Colab. Outputs are not committed.

`train_nussinov.ipynb` enables `jax_enable_x64` — see below.

## Repository layout

```
rna_structure_extraction/
  algorithms/            differentiable Nussinov DP and Sinkhorn
  models/                BaseModel, MLP architectures, the three models
  extraction_algorithms/ the four decoders + the ExtractionMethod wrapper
  utils/                 CT loading, encoding, losses, metrics, evaluation,
                         statistics, plotting, RiNALMo ArchiveII helpers
scripts/                 training and evaluation notebooks
```

## Third-party code

Some extraction logic is adapted from external projects.

### RiNALMo-derived logic

- Local files: `extraction_algorithms/rinalmo_extraction.py`, `utils/ss_metrics.py`
- Upstream project: RiNALMo (`sec_struct.py`)
- Use here: secondary-structure file parsing, greedy extraction, and the `ss_f1` /
  `ss_precision` / `ss_recall` metrics (which allow one-step flexible pairings by
  default)

### SPOT-RNA-style logic

- Local file: `extraction_algorithms/spotRNA_extraction.py`
- Upstream project: SPOT-RNA
- Use here: post-processing that converts pairwise scores to a structure adjacency
  prediction, including multiplet and lone-pair handling

### Attribution and license notes

- Preserve upstream attribution headers in adapted files.
- Verify and include compatible upstream license texts before external release.
- If code is updated from upstream, record the source URL and commit/tag used.
