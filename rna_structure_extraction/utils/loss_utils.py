"""Reusable loss-related utilities shared across model implementations."""

import jax
import jax.numpy as jnp


def make_seq_len_mask_fn(MAX_N):
    idx = jnp.arange(MAX_N)

    @jax.jit
    def seq_len_mask(one_hot_seq):
        n = jnp.sum(jnp.any(one_hot_seq != 0, axis=-1))
        valid = idx < n
        valid_square = valid[:, None] & valid[None, :]
        mask = jnp.triu(valid_square).astype(jnp.float32)
        return mask

    return seq_len_mask


def calc_class_balanced_weights(target, valid_mask):
    count_pos = jnp.sum(target * valid_mask)
    count_neg = jnp.sum((1.0 - target) * valid_mask)

    count_pos = jnp.maximum(count_pos, 1.0)
    count_neg = jnp.maximum(count_neg, 1.0)

    n = count_pos + count_neg
    beta = (n - 1.0) / n

    pos_weight = (1.0 - beta) / (1.0 - beta**count_pos)
    neg_weight = (1.0 - beta) / (1.0 - beta**count_neg)

    return pos_weight, neg_weight


def class_balanced_binary_cross_entropy(probs, target, valid_mask, eps=1e-6):
    """Class-balanced BCE from probabilities.

    Uses eps=1e-6 (not 1e-8) because in float32 `1 - 1e-8` rounds to `1.0`,
    making the upper clip a no-op and causing `log(0) = -inf` and then
    `0 * -inf = NaN` for paired positions. 1e-6 is safely representable.
    """
    pos_w, neg_w = calc_class_balanced_weights(target, valid_mask)

    p = jnp.clip(probs, eps, 1 - eps)

    pos_vals = jnp.sum(target * jnp.log(p) * valid_mask)
    neg_vals = jnp.sum((1 - target) * jnp.log(1 - p) * valid_mask)

    bce_loss = -((pos_w * pos_vals) + (neg_w * neg_vals))

    return bce_loss, {
        "pos_weight": pos_w,
        "neg_weight": neg_w,
    }


def class_balanced_bce_from_logits(logits, target, valid_mask):
    """Numerically stable class-balanced BCE computed directly from raw logits.

    Uses softplus identities so it is safe for any logit magnitude:
      -log(sigmoid(W))   = softplus(-W)
      -log(1-sigmoid(W)) = softplus(W)

    Prefer this over `class_balanced_binary_cross_entropy` when the caller
    has access to raw logits (before sigmoid).
    """
    pos_w, neg_w = calc_class_balanced_weights(target, valid_mask)

    pos_vals = jnp.sum(target * jax.nn.softplus(-logits) * valid_mask)
    neg_vals = jnp.sum((1 - target) * jax.nn.softplus(logits) * valid_mask)

    bce_loss = pos_w * pos_vals + neg_w * neg_vals

    return bce_loss, {
        "pos_weight": pos_w,
        "neg_weight": neg_w,
    }


def weighted_binary_cross_entropy(
    probs, target, valid_mask, pos_weight: float = 1.0, eps: float = 1e-8
):
    """
    Weighted BCE over a valid region mask with a fixed positive-class weight.

    This is intentionally different from class-balanced weighting: `pos_weight`
    is user-configured and does not depend on class counts in each sample.
    """
    p = jnp.clip(probs, eps, 1 - eps)

    pos_mask = target * valid_mask
    neg_mask = (1.0 - target) * valid_mask
    weights = (pos_weight * pos_mask) + neg_mask

    bce_mat = -(target * jnp.log(p) + (1.0 - target) * jnp.log(1.0 - p))
    loss = jnp.sum(weights * bce_mat) / jnp.maximum(jnp.sum(valid_mask), 1.0)

    return loss, {
        "pos_weight": jnp.asarray(pos_weight, dtype=p.dtype),
    }


def class_balanced_mse_loss(logits, target, valid_mask):
    """Class-balanced MSE over a valid region mask."""
    pos_w, neg_w = calc_class_balanced_weights(target, valid_mask)

    mse_mat = (logits - target) ** 2
    weight_mat = valid_mask * (target * pos_w + (1.0 - target) * neg_w)
    loss = jnp.sum(weight_mat * mse_mat) / jnp.maximum(jnp.sum(weight_mat), 1.0)

    return loss, {
        "pos_weight": pos_w,
        "neg_weight": neg_w,
    }


def weighted_mse_loss(logits, target, valid_mask, pos_weight: float = 1.0):
    """
    MSE over a valid region mask with a fixed positive-class weight.

    This mirrors the old non class-balanced weighted-MSE style where
    `pos_weight` is configured manually.
    """
    mse_mat = (logits - target) ** 2
    pos_mask = target * valid_mask
    neg_mask = (1.0 - target) * valid_mask
    weights = (pos_weight * pos_mask) + neg_mask
    loss = jnp.sum(weights * mse_mat) / jnp.maximum(jnp.sum(valid_mask), 1.0)

    return loss, {
        "pos_weight": jnp.asarray(pos_weight, dtype=mse_mat.dtype),
    }


# Backward-compatible alias.
class_balanced_MSE_loss = class_balanced_mse_loss


# NON BATCHED class balanced BCE
# def class_balanced_binary_cross_entropy_OLD(x, target, weights, max_n, tri_mask):
#     valid_mask = build_length_pair_mask(x, max_n, tri_mask)
#     n = jnp.sum(valid_mask)
#     pos_weight, neg_weight = calc_class_balanced_weights(target, valid_mask)
#
#     log_weights = jnp.log(weights)
#
#     sum_pos_vals = jnp.sum(target * valid_mask * log_weights)
#     sum_neg_vals = jnp.sum((valid_mask * log_weights) * -(1 - target))
#
#     bce = (-1 / n) * ((pos_weight * sum_pos_vals) + (neg_weight * sum_neg_vals))
#
#     return bce
#


def l2_regularization(params, l2_lambda: float) -> jnp.ndarray:
    """Compute `l2_lambda * sum(||p||^2)` over a parameter pytree."""
    if not l2_lambda:
        return jnp.array(0.0, dtype=jnp.float32)
    return l2_lambda * sum(jnp.sum(p**2) for p in jax.tree_util.tree_leaves(params))
