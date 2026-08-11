import jax.numpy as jnp

valid_pairs_mat = jnp.array(
    [
        [0, 0, 0, 0, 0],  # 0 = PAD
        [0, 0, 1, 0, 0],  # 1 = A
        [0, 1, 0, 1, 0],  # 2 = U
        [0, 0, 1, 0, 1],  # 3 = G
        [0, 0, 0, 1, 0],  # 4 = C
    ],
    dtype=jnp.float32,
)

base_to_index = {"A": 1, "U": 2, "G": 3, "C": 4, "N": 0}
