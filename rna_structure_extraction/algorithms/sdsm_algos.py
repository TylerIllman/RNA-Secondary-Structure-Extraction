import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def preprocess_sdsm_energies(energies: jnp.ndarray, beta: float) -> jnp.ndarray:
    """
    Convert raw energy scores into a strictly positive symmetric matrix for Sinkhorn.

    Args:
        energies: Raw pairwise energy matrix of shape (N, N).
        beta: Inverse-temperature scaling factor.

    Returns:
        Positive symmetric matrix suitable for Sinkhorn normalization.
    """
    sym_energies = jnp.triu(energies) + jnp.triu(energies, k=1).T
    sym_energies = jnp.clip(sym_energies, -10.0, 10.0)
    return jnp.exp(-beta * sym_energies)


def iter_sk(A, max_iters=100, tol=1e-8):
    def step_fn(carry, _):
        x, converged = carry

        # Always do the update, but mask it if already converged
        eps = 1e-8
        x_new = x / (jnp.sum(x, axis=0, keepdims=True) + eps)
        x_new = x_new / (jnp.sum(x_new, axis=1, keepdims=True) + eps)
        x_new = 0.5 * (x_new + x_new.T)

        # Convergence condition
        row_diff = jnp.max(jnp.abs(jnp.sum(x_new, axis=1) - 1.0))
        col_diff = jnp.max(jnp.abs(jnp.sum(x_new, axis=0) - 1.0))
        new_converged = jnp.logical_and(row_diff < tol, col_diff < tol)

        # If already converged, keep previous x
        x_out = jax.lax.select(converged, x, x_new)
        converged_out = jnp.logical_or(converged, new_converged)

        return (x_out, converged_out), x_out  # carry, output

    init = (A, False)
    (final_x, _), _ = jax.lax.scan(step_fn, init, None, length=max_iters)

    return max_iters, final_x


def iter_sk_numpy(A, max_iters=100, tol=1e-8):
    x = A.copy()
    for _ in range(max_iters):
        prev_x = x.copy()
        x = x / (np.sum(x, axis=0, keepdims=True) + 1e-8)
        x = x / (np.sum(x, axis=1, keepdims=True) + 1e-8)
        x = 0.5 * (x + x.T)

        row_diff = np.max(np.abs(np.sum(x, axis=1) - 1.0))
        col_diff = np.max(np.abs(np.sum(x, axis=0) - 1.0))
        if row_diff < tol and col_diff < tol:
            break

    return _, x
