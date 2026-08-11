"""Nussinov preprocessing and dynamic-programming utilities."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from ..utils.constants import valid_pairs_mat


@jax.jit
def prepare_nussinov_logW(
    seq: jnp.ndarray,
    logW: jnp.ndarray,
    valid_pairs_mat=valid_pairs_mat,
):
    """
    Prepare masked log-weights for the log-space Nussinov DP.

    Args:
        seq: Integer-encoded sequence of shape (N,) with 0 as padding.
        logW: Pairwise log-weight matrix of shape (N, N).
        valid_pairs_mat: Canonical base-pair validity lookup matrix.

    Returns:
        Tuple `(log_bp, log_unpaired)` where:
        - `log_bp` has valid i<j pair entries and large negative values elsewhere.
        - `log_unpaired` contains diagonal unpaired log-weights for valid nts.
    """
    NEG_LARGE = jnp.array(-1e9, dtype=logW.dtype)
    n = seq.shape[0]

    is_valid = seq != 0  # (N,)

    # Pair legality mask from sequence
    allowed_pairs = valid_pairs_mat[seq[:, None], seq[None, :]].astype(bool)
    allowed_pairs = allowed_pairs & (is_valid[:, None] & is_valid[None, :])

    # Only allow i<j for pairing (strict upper triangle), so diag is masked
    upper = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    allowed_pairs = allowed_pairs & upper

    # Pair log-weights (diag/lower masked)
    log_bp = jnp.where(allowed_pairs, logW, NEG_LARGE)

    # Unpaired log-weights come from the diagonal of *logW* (not log_bp)
    diag_logW = jnp.diag(logW)  # (N,)
    log_unpaired = jnp.where(is_valid, diag_logW, NEG_LARGE)

    return log_bp, log_unpaired


@jax.jit
def preprocess_nussinov(seq, energies, valid_pairs_mat=valid_pairs_mat):
    """
    Preprocess energies into Nussinov pair/unpaired weights.

    Processing details:
    - invalid pairs are mapped to a fixed high energy before exponentiation,
    - padded rows/cols are set to neutral multiplicative identity for pair weights,
    - only strict upper-triangle pair weights are kept.
    """
    n = len(seq)
    seq_inds = jnp.arange(n**2)

    def mask_valid_pairs(i):
        bi = i % n
        bj = i // n
        return valid_pairs_mat[seq[bi], seq[bj]]

    mask = jax.vmap(mask_valid_pairs)(seq_inds).reshape((n, n))

    # Convert energies to Boltzmann weights
    masked_energies = jnp.where(mask == 1, energies, 10.0)
    weights = jnp.exp(-masked_energies)

    # Create sequence length mask (1 inside sequence, 0 outside)
    is_valid = seq != 0
    seq_mask = jnp.outer(is_valid, is_valid)

    # Keep weights in valid region, set to 1.0 elsewhere
    bp_weights = jnp.where(seq_mask, weights, 1.0)
    bp_weights = jnp.triu(bp_weights, k=1)

    # Unpaired: 1.0 for padding, exp(-energy) otherwise
    diag_energies = jnp.diag(energies)
    unpaired_weights = jnp.where(is_valid, jnp.exp(-diag_energies), 1.0)

    return bp_weights, unpaired_weights


def make_jax_nussinov_log(n: int, min_hairpin: int = 0):
    """Create a log-space Nussinov partition function for fixed length `n`."""

    @jax.jit
    def nussinov_log(log_bp: jnp.ndarray, log_unpaired: jnp.ndarray):
        NEG_LARGE = jnp.array(-1e9, dtype=jnp.result_type(log_bp, log_unpaired))
        ks = jnp.arange(n)

        def process_i(i_, log_dp):
            i = n - i_ - 1

            def process_j(j):
                def compute():
                    log_z_ip1j = jax.lax.select(
                        i + 1 > j,
                        jnp.array(0.0, dtype=log_dp.dtype),
                        log_dp[i + 1, j],
                    )
                    log_unpaired_term = log_z_ip1j + log_unpaired[i]

                    def log_term_k(k):
                        log_left = jax.lax.select(
                            i + 1 > k - 1,
                            jnp.array(0.0, dtype=log_dp.dtype),
                            log_dp[i + 1, k - 1],
                        )
                        log_right = jax.lax.select(
                            k + 1 > j,
                            jnp.array(0.0, dtype=log_dp.dtype),
                            log_dp[k + 1, j],
                        )

                        log_term = log_bp[i, k] + log_left + log_right
                        valid = jnp.logical_and(i + min_hairpin < k, k <= j)
                        return jax.lax.select(valid, log_term, NEG_LARGE)

                    log_paired_term = logsumexp(jax.vmap(log_term_k)(ks))
                    return jnp.logaddexp(log_unpaired_term, log_paired_term)

                return jax.lax.select(j >= i, compute(), NEG_LARGE)

            return log_dp.at[i].set(jax.vmap(process_j)(ks))

        init = jnp.full((n, n), NEG_LARGE, dtype=jnp.result_type(log_bp, log_unpaired))
        log_dp = jax.lax.fori_loop(0, n, process_i, init)
        return log_dp[0, n - 1]

    return nussinov_log


def make_jax_nussinov(n: int, min_hairpin: int = 0):
    """
    Create a value-space Nussinov partition function for fixed length `n`.

    The returned function expects pair and unpaired weights and computes
    `Z(0, n-1)` using dynamic programming with optional minimum hairpin size.
    """

    @jax.jit
    def nussinov(bp_weights, unpaired_weights, per_nt_scale=1.0):
        seq_inds = jnp.arange(n)

        def process_i(i_: int, dp_table):
            """Process i-th row of dp_table"""
            # Iterate backwards through i
            i = n - i_ - 1

            def process_j(j: int):
                """Process j-th element of i-th row"""
                unpaired_sm = (
                    jax.lax.select(i + 1 > j, 1.0, dp_table[i + 1, j])
                    * unpaired_weights[i]
                    * per_nt_scale
                )

                def process_k(k: int):
                    ip1 = jax.lax.select(i + 1 > k - 1, 1.0, dp_table[i + 1, k - 1])
                    kp1 = jax.lax.select(k + 1 > j, 1.0, dp_table[k + 1, j])
                    res = bp_weights[i, k] * ip1 * kp1
                    res = jax.lax.select(
                        jnp.logical_and(i + min_hairpin < k, k <= j), res, 0.0
                    )
                    return res * per_nt_scale * per_nt_scale

                paired_sm = jnp.sum(jax.vmap(process_k)(seq_inds))
                res = jax.lax.select(j >= i, unpaired_sm + paired_sm, 0.0)
                return res

            return dp_table.at[i].set(jax.vmap(process_j)(seq_inds))

        init_dp = jnp.zeros((n, n))
        return jax.lax.fori_loop(0, n, process_i, init_dp)[0, n - 1]

    return nussinov


@jax.jit
def log_weight_of_target(y: jnp.ndarray, energies: jnp.ndarray, per_nt_scale: float):
    """
    Compute log-weight of the target structure under predicted energies.

    Args:
        y: Target matrix of shape (N, N).
        energies: Predicted energy matrix of shape (N, N).
        per_nt_scale: Per-nucleotide multiplicative scale.

    Returns:
        Scalar log-weight of the target structure.
    """
    n = energies.shape[0]
    tri = jnp.triu(jnp.ones((n, n), dtype=energies.dtype), k=1)
    y_upper = y * tri
    y_diag = jnp.diag(y)

    # contributions from weights exp(-E)
    logW_pairs = jnp.sum(y_upper * (-energies))
    logW_unpaired = jnp.sum(y_diag * (-jnp.diag(energies)))

    scale_term = n * jnp.log(per_nt_scale)

    return logW_pairs + logW_unpaired + scale_term


@jax.jit
def log_energy_of_predicted_structure(target_matrix, energies, per_nt_scale=1.0):
    """
    Compute the target-structure score used in the Nussinov training loss.

    Args:
        target_matrix: Processed target matrix (N, N), including diagonal unpaired marks.
        energies: Predicted energy matrix of shape (N, N).
        per_nt_scale: Per-nucleotide multiplicative scale.

    Returns:
        Scalar target score `-sum(target_matrix * energies) + N * log(per_nt_scale)`.
    """

    n = energies.shape[0]
    sum_weights = jnp.sum(target_matrix * energies)
    return -sum_weights + n * jnp.log(per_nt_scale)  # sign fixed
