from .types import ExtractionAlgorithm, ExtractionMethod


def graph_matching_structure_extraction(*args, **kwargs):
    from .graph_matching_extraction import (
        graph_matching_structure_extraction as _graph_matching_structure_extraction,
    )

    return _graph_matching_structure_extraction(*args, **kwargs)


def nussinov_structure_extraction(*args, **kwargs):
    from .nussinov_extraction import (
        nussinov_structure_extraction as _nussinov_structure_extraction,
    )

    return _nussinov_structure_extraction(*args, **kwargs)


def rinalmo_structure_extraction(*args, **kwargs):
    from .rinalmo_extraction import (
        rinalmo_structure_extraction as _rinalmo_structure_extraction,
    )

    return _rinalmo_structure_extraction(*args, **kwargs)


def spot_rna_structure_extraction(*args, **kwargs):
    from .spotRNA_extraction import (
        spot_rna_structure_extraction as _spot_rna_structure_extraction,
    )

    return _spot_rna_structure_extraction(*args, **kwargs)


def ss_f1(*args, **kwargs):
    from .rinalmo_extraction import ss_f1 as _ss_f1

    return _ss_f1(*args, **kwargs)


__all__ = [
    "ExtractionAlgorithm",
    "ExtractionMethod",
    "graph_matching_structure_extraction",
    "nussinov_structure_extraction",
    "rinalmo_structure_extraction",
    "spot_rna_structure_extraction",
    "ss_f1",
]
