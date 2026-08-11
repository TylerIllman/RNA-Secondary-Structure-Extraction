def plot(*args, **kwargs):
    """Lazy import wrapper for plotting helper."""
    from .plotting import plot as _plot

    return _plot(*args, **kwargs)


def set_plot_style_defaults(*args, **kwargs):
    """Lazy import wrapper for plot style helper."""
    from .plotting import set_plot_style_defaults as _set_plot_style_defaults

    return _set_plot_style_defaults(*args, **kwargs)


def plot_permutation_histogram_grid(*args, **kwargs):
    """Lazy import wrapper for permutation histogram plotting."""
    from .plotting import plot_permutation_histogram_grid as _plot_perm_hist

    return _plot_perm_hist(*args, **kwargs)


def plot_pairwise_method_scatter_grid(*args, **kwargs):
    """Lazy import wrapper for pairwise scatter plotting."""
    from .plotting import (
        plot_pairwise_method_scatter_grid as _plot_pairwise_method_scatter_grid,
    )

    return _plot_pairwise_method_scatter_grid(*args, **kwargs)


def infer_method_columns(*args, **kwargs):
    """Lazy import wrapper for result-column inference."""
    from .statistical_significance import infer_method_columns as _infer_method_columns

    return _infer_method_columns(*args, **kwargs)


def bootstrap_permutation_test(*args, **kwargs):
    """Lazy import wrapper for one-tailed permutation testing."""
    from .statistical_significance import (
        bootstrap_permutation_test as _bootstrap_permutation_test,
    )

    return _bootstrap_permutation_test(*args, **kwargs)


def run_all_pairwise_tests(*args, **kwargs):
    """Lazy import wrapper for all directional pairwise method tests."""
    from .statistical_significance import (
        run_all_pairwise_tests as _run_all_pairwise_tests,
    )

    return _run_all_pairwise_tests(*args, **kwargs)


def run_model_vs_model_tests(*args, **kwargs):
    """Lazy import wrapper for model-vs-model method tests."""
    from .statistical_significance import (
        run_model_vs_model_tests as _run_model_vs_model_tests,
    )

    return _run_model_vs_model_tests(*args, **kwargs)


def default_archiveii_ct_root(*args, **kwargs):
    """Lazy import wrapper for ArchiveII CT-root inference."""
    from .rinalmo_testing import default_archiveii_ct_root as _default_archiveii_ct_root

    return _default_archiveii_ct_root(*args, **kwargs)


def list_archiveii_rinalmo_representation_dirs(*args, **kwargs):
    """Lazy import wrapper for ArchiveII family-folder discovery."""
    from .rinalmo_testing import (
        list_archiveii_rinalmo_representation_dirs as _list_archiveii_rinalmo_representation_dirs,
    )

    return _list_archiveii_rinalmo_representation_dirs(*args, **kwargs)


def load_archiveii_rinalmo_prediction_records(*args, **kwargs):
    """Lazy import wrapper for RiNALMo ArchiveII prediction loading."""
    from .rinalmo_testing import (
        load_archiveii_rinalmo_prediction_records as _load_archiveii_rinalmo_prediction_records,
    )

    return _load_archiveii_rinalmo_prediction_records(*args, **kwargs)


def build_archiveii_rinalmo_extraction_methods(*args, **kwargs):
    """Lazy import wrapper for the default ArchiveII extraction methods."""
    from .rinalmo_testing import (
        build_archiveii_rinalmo_extraction_methods as _build_archiveii_rinalmo_extraction_methods,
    )

    return _build_archiveii_rinalmo_extraction_methods(*args, **kwargs)


def evaluate_archiveii_rinalmo_folder(*args, **kwargs):
    """Lazy import wrapper for single-folder RiNALMo ArchiveII evaluation."""
    from .rinalmo_testing import (
        evaluate_archiveii_rinalmo_folder as _evaluate_archiveii_rinalmo_folder,
    )

    return _evaluate_archiveii_rinalmo_folder(*args, **kwargs)


__all__ = [
    "plot",
    "set_plot_style_defaults",
    "plot_permutation_histogram_grid",
    "plot_pairwise_method_scatter_grid",
    "infer_method_columns",
    "bootstrap_permutation_test",
    "run_all_pairwise_tests",
    "run_model_vs_model_tests",
    "default_archiveii_ct_root",
    "list_archiveii_rinalmo_representation_dirs",
    "load_archiveii_rinalmo_prediction_records",
    "build_archiveii_rinalmo_extraction_methods",
    "evaluate_archiveii_rinalmo_folder",
]
