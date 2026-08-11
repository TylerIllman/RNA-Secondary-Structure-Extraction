"""Utilities for evaluating precomputed RiNALMo ArchiveII outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..extraction_algorithms.types import ExtractionMethod
from .data_handling import load_ct_file
from .types import PredictionRecord


def _find_archiveii_output_root(representation_source: Path) -> Path:
    for candidate in (representation_source, *representation_source.parents):
        if candidate.name == "archiveII" and candidate.parent.name == "outputs":
            return candidate

    raise ValueError(
        "Could not infer the RiNALMo ArchiveII output root from "
        f"'{representation_source}'. Pass ct_root explicitly or use a path inside "
        "'.../outputs/archiveII'."
    )


def default_archiveii_ct_root(
    representation_source: str | os.PathLike[str],
) -> Path:
    """
    Infer RiNALMo's ArchiveII master CT directory from any path inside outputs/archiveII.
    """
    representation_source = Path(representation_source).expanduser().resolve()
    archiveii_root = _find_archiveii_output_root(representation_source)
    return archiveii_root.parent.parent / "ss_data" / "archiveII_full"


def list_archiveii_rinalmo_representation_dirs(
    archiveii_output_root: str | os.PathLike[str],
) -> list[Path]:
    """
    List family directories under outputs/archiveII that contain a representations folder.
    """
    archiveii_output_root = Path(archiveii_output_root).expanduser().resolve()
    if not archiveii_output_root.exists():
        raise FileNotFoundError(
            f"ArchiveII output directory '{archiveii_output_root}' does not exist."
        )
    if not archiveii_output_root.is_dir():
        raise NotADirectoryError(
            f"ArchiveII output path '{archiveii_output_root}' is not a directory."
        )

    representation_dirs = sorted(
        path
        for path in archiveii_output_root.iterdir()
        if path.is_dir() and (path / "representations").is_dir()
    )
    if not representation_dirs:
        raise FileNotFoundError(
            f"No family folders with a 'representations' directory were found under '{archiveii_output_root}'."
        )

    return representation_dirs


def _resolve_representation_files(representation_source: Path) -> list[Path]:
    """
    Accept either:
      - outputs/archiveII
      - outputs/archiveII/<family>
      - outputs/archiveII/<family>/representations
    """
    if representation_source.name == "representations":
        representation_files = sorted(representation_source.glob("*_logits.npy"))
    elif (representation_source / "representations").is_dir():
        representation_files = sorted(
            (representation_source / "representations").glob("*_logits.npy")
        )
    else:
        representation_files = sorted(
            representation_source.rglob("representations/*_logits.npy")
        )

    if not representation_files:
        raise FileNotFoundError(
            f"No '*_logits.npy' representation files found under '{representation_source}'."
        )

    return representation_files


def _build_ct_file_lookup(ct_root: Path) -> dict[str, Path]:
    ct_files = sorted(ct_root.rglob("*.ct"))
    if not ct_files:
        raise FileNotFoundError(f"No CT files found under '{ct_root}'.")

    lookup: dict[str, Path] = {}
    duplicate_names: dict[str, list[Path]] = {}

    for ct_file in ct_files:
        key = ct_file.stem
        if key in lookup:
            duplicate_names.setdefault(key, [lookup[key]]).append(ct_file)
            continue
        lookup[key] = ct_file

    if duplicate_names:
        duplicate_summary = ", ".join(
            f"{name} ({len(paths)} files)"
            for name, paths in sorted(duplicate_names.items())
        )
        raise ValueError(
            f"Duplicate CT basenames found under '{ct_root}': {duplicate_summary}"
        )

    return lookup


def _representation_stem(representation_file: Path) -> str:
    stem = representation_file.stem
    suffix = "_logits"
    if not stem.endswith(suffix):
        raise ValueError(
            f"Expected representation file ending with '{suffix}.npy', got '{representation_file.name}'."
        )
    return stem[: -len(suffix)]


def load_archiveii_rinalmo_prediction_records(
    representation_source: str | os.PathLike[str],
    ct_root: str | os.PathLike[str] | None = None,
    upper_triangle_targets: bool = True,
    strict: bool = True,
) -> list[PredictionRecord]:
    """
    Load RiNALMo ArchiveII logits into PredictionRecord objects.

    ``representation_source`` may be the full ArchiveII output root, a single
    family folder such as ``.../archiveII/16s``, or a direct
    ``.../archiveII/16s/representations`` folder.
    """
    representation_source = Path(representation_source).expanduser().resolve()
    if not representation_source.exists():
        raise FileNotFoundError(
            f"Representation source '{representation_source}' does not exist."
        )
    if not representation_source.is_dir():
        raise NotADirectoryError(
            f"Representation source '{representation_source}' is not a directory."
        )

    if ct_root is None:
        ct_root = default_archiveii_ct_root(representation_source)
    ct_root = Path(ct_root).expanduser().resolve()
    if not ct_root.exists():
        raise FileNotFoundError(f"CT directory '{ct_root}' does not exist.")
    if not ct_root.is_dir():
        raise NotADirectoryError(f"CT path '{ct_root}' is not a directory.")

    representation_files = _resolve_representation_files(representation_source)
    ct_lookup = _build_ct_file_lookup(ct_root)
    prediction_records: list[PredictionRecord] = []
    missing_targets: list[str] = []

    for representation_file in representation_files:
        record_stem = _representation_stem(representation_file)
        ct_file = ct_lookup.get(record_stem)
        if ct_file is None:
            if strict:
                missing_targets.append(record_stem)
            continue

        seq, target_adj = load_ct_file(str(ct_file))
        if seq is None or target_adj is None:
            raise ValueError(f"Failed to parse CT file '{ct_file}'.")

        pred_matrix = np.asarray(np.load(representation_file), dtype=np.float32)
        if pred_matrix.ndim != 2 or pred_matrix.shape[0] != pred_matrix.shape[1]:
            raise ValueError(
                f"Expected square logits matrix in '{representation_file}', got shape {pred_matrix.shape}."
            )

        seq_len = len(seq)
        if target_adj.shape != (seq_len, seq_len):
            raise ValueError(
                f"CT target shape {target_adj.shape} does not match sequence length {seq_len} for '{ct_file}'."
            )
        if pred_matrix.shape != (seq_len, seq_len):
            raise ValueError(
                f"Logits shape {pred_matrix.shape} does not match sequence length {seq_len} for '{representation_file}'."
            )

        target_matrix = np.triu(target_adj) if upper_triangle_targets else target_adj

        prediction_records.append(
            PredictionRecord(
                name=ct_file.name,
                seq=seq,
                target_adj=np.asarray(target_matrix, dtype=np.float32),
                pred_matrix=pred_matrix,
            )
        )

    if missing_targets:
        missing_preview = ", ".join(sorted(missing_targets)[:5])
        extra_note = "..." if len(missing_targets) > 5 else ""
        raise FileNotFoundError(
            f"Missing CT targets for {len(missing_targets)} representation files under '{ct_root}': "
            f"{missing_preview}{extra_note}"
        )

    return prediction_records


def build_archiveii_rinalmo_extraction_methods() -> list[ExtractionMethod]:
    """
    Build the default extraction-method set for RiNALMo ArchiveII output testing.
    """
    from ..extraction_algorithms import (
        graph_matching_structure_extraction,
        nussinov_structure_extraction,
        rinalmo_structure_extraction,
        spot_rna_structure_extraction,
    )

    return [
        ExtractionMethod("graph", graph_matching_structure_extraction),
        ExtractionMethod("nussinov", nussinov_structure_extraction),
        ExtractionMethod(
            "rinalmo",
            rinalmo_structure_extraction,
            {"sigmoid_required": True, "threshold": 0.5},
        ),
        ExtractionMethod(
            "spot",
            spot_rna_structure_extraction,
            {"sigmoid_required": True, "Threshold": 0.335},
        ),
    ]


def evaluate_archiveii_rinalmo_folder(
    representation_source: str | os.PathLike[str],
    ct_root: str | os.PathLike[str] | None = None,
    methods: Sequence[ExtractionMethod] | None = None,
    output_csv: str | os.PathLike[str] | None = None,
    upper_triangle_targets: bool = True,
    strict: bool = True,
    n_jobs: int = -1,
    backend: str = "threading",
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Load one RiNALMo ArchiveII folder, evaluate extraction methods, and optionally save a CSV.

    ``backend="threading"`` is the default here because it gives more reliable
    live per-sequence output in notebook environments when ``verbose=True``.
    """
    predictions = load_archiveii_rinalmo_prediction_records(
        representation_source=representation_source,
        ct_root=ct_root,
        upper_triangle_targets=upper_triangle_targets,
        strict=strict,
    )

    if methods is None:
        methods = build_archiveii_rinalmo_extraction_methods()

    from .extraction_eval import evaluate_extractions

    df = evaluate_extractions(
        predictions,
        methods=methods,
        n_jobs=n_jobs,
        backend=backend,
        verbose=verbose,
    )

    if output_csv is not None:
        output_csv = Path(output_csv).expanduser().resolve()
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)

    return df


__all__ = [
    "build_archiveii_rinalmo_extraction_methods",
    "default_archiveii_ct_root",
    "evaluate_archiveii_rinalmo_folder",
    "list_archiveii_rinalmo_representation_dirs",
    "load_archiveii_rinalmo_prediction_records",
]
