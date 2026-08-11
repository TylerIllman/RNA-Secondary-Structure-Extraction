import jax.numpy as jnp
import networkx as nx

from rna_structure_extraction.utils.encode_decode import pairs_to_adj_mat

base_to_index = {"A": 1, "U": 2, "G": 3, "C": 4, "N": 0}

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


def graph_matching_structure_extraction(
    weights: jnp.ndarray,
    seq: str,
    min_loop_length: int = 3,
    valid_pairs_mat=valid_pairs_mat,
) -> jnp.ndarray:
    """
    Extracts an RNA secondary structure by solving a maximum weight matching problem
    on a graph constructed from the pairwise weight matrix.

    For each nucleotide, a dummy node is added to represent remaining unpaired.
    Edges are added between:
      - Real node and its dummy node (for unpaired bases).
      - Real nodes (i, j) if i and j can pair and satisfy the loop length constraint.

    Args:
        weight_matrix (np.ndarray): Pairwise weight matrix of shape (n, n),
                                    where weight_matrix[i][j] represents confidence or energy
                                    for pairing base i with base j.
        sequence (str): RNA sequence string.
        min_loop_length (int): Minimum number of unpaired bases between i and j (default: 3).

    Returns:
        np.ndarray: Binary adjacency matrix of shape (n, n), where (i, j) = 1 indicates a base pair.
    """
    assert jnp.all(
        jnp.isclose(weights, jnp.transpose(weights))
    ), "Weight matrix must be symmetric!"

    n = len(seq)
    G = nx.Graph()

    # add real vertices 0 … n-1
    G.add_nodes_from(range(n))

    # create one dummy vertex per real vertex:  n … 2n-1
    for i in range(n):
        dummy = n + i
        G.add_node(dummy)

        # edge "stay unpaired"
        G.add_edge(i, dummy, weight=weights[i][i])

    # add allowed pair edges
    for i in range(n):
        for j in range(i + min_loop_length, n):
            base_i = base_to_index.get(seq[i], 0)
            base_j = base_to_index.get(seq[j], 0)

            if valid_pairs_mat[base_i, base_j] == 1 and weights[i][j] > 0:
                G.add_edge(i, j, weight=weights[i][j])

    matching = nx.max_weight_matching(G)

    # keep only real–real edges
    real_pairs = [(u, v) if u < v else (v, u) for u, v in matching if u < n and v < n]

    res_adj_mat = pairs_to_adj_mat(real_pairs, n)

    return res_adj_mat
