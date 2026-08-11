"""SPOT-RNA style structure-extraction utilities.

This module adapts the post-processing logic used by SPOT-RNA style decoding.
See `README.md` ("Third-Party Code") for attribution and licensing notes.
"""

import os

import numpy as np

from rna_structure_extraction.utils.encode_decode import pairs_to_adj_mat


def one_hot(seq):
    RNN_seq = seq
    BASES = "AUCG"
    bases = np.array([base for base in BASES])
    feat = np.concatenate(
        [
            (
                [(bases == base.upper()).astype(int)]
                if str(base).upper() in BASES
                else np.array([[-1] * len(BASES)])
            )
            for base in RNN_seq
        ]
    )

    return feat


def z_mask(seq_len):
    mask = np.ones((seq_len, seq_len))
    return np.triu(mask, 2)


def l_mask(inp, seq_len):
    temp = []
    mask = np.ones((seq_len, seq_len))
    for k, K in enumerate(inp):
        if np.any(K == -1):
            temp.append(k)
    mask[temp, :] = 0
    mask[:, temp] = 0
    return np.triu(mask, 2)


def get_data(seq):
    seq_len = len(seq)
    one_hot_feat = one_hot(seq)
    zero_mask = z_mask(seq_len)[None, :, :, None]
    label_mask = l_mask(one_hot_feat, seq_len)
    temp = one_hot_feat[None, :, :]
    temp = np.tile(temp, (temp.shape[1], 1, 1))
    feature = np.concatenate([temp, np.transpose(temp, [1, 0, 2])], 2)

    return (
        seq_len,
        [i for i in (feature.astype(float)).flatten()],
        [i for i in zero_mask.flatten()],
        [i for i in label_mask.flatten()],
        [i for i in label_mask.flatten()],
    )


def hair_pin_assumption(pred_pairs):
    pred_pairs_all = [i[:2] for i in pred_pairs]
    bad_pairs = []
    for i in pred_pairs_all:
        if abs(i[0] - i[1]) < 3:
            bad_pairs.append(i)
    return bad_pairs


def flatten(x):
    result = []
    for el in x:
        if hasattr(el, "__iter__") and not isinstance(el, str):
            result.extend(flatten(el))
        else:
            result.append(el)
    return result


def type_pairs(pairs, sequence):
    sequence = [i.upper() for i in sequence]

    AU_pair = []
    GC_pair = []
    GU_pair = []
    other_pairs = []
    for i in pairs:
        if [sequence[i[0]], sequence[i[1]]] in [["A", "U"], ["U", "A"]]:
            AU_pair.append(i)
        elif [sequence[i[0]], sequence[i[1]]] in [["G", "C"], ["C", "G"]]:
            GC_pair.append(i)
        elif [sequence[i[0]], sequence[i[1]]] in [["G", "U"], ["U", "G"]]:
            GU_pair.append(i)
        else:
            other_pairs.append(i)
    watson_pairs_t = AU_pair + GC_pair
    wobble_pairs_t = GU_pair
    other_pairs_t = other_pairs
    return watson_pairs_t, wobble_pairs_t, other_pairs_t


def multiplets_pairs(pred_pairs):

    pred_pair = [i[:2] for i in pred_pairs]
    temp_list = flatten(pred_pair)
    temp_list.sort()
    new_list = sorted(set(temp_list))
    dup_list = []
    for i in range(len(new_list)):
        if temp_list.count(new_list[i]) > 1:
            dup_list.append(new_list[i])

    dub_pairs = []
    for e in pred_pair:
        if e[0] in dup_list:
            dub_pairs.append(e)
        elif e[1] in dup_list:
            dub_pairs.append(e)

    temp3 = []
    for i in dup_list:
        temp4 = []
        for k in dub_pairs:
            if i in k:
                temp4.append(k)
        temp3.append(temp4)

    return temp3


def multiplets_free_bp(pred_pairs, y_pred):
    L = len(pred_pairs)
    multiplets_bp = multiplets_pairs(pred_pairs)
    save_multiplets = []
    while len(multiplets_bp) > 0:
        remove_pairs = []
        for i in multiplets_bp:
            save_prob = []
            for j in i:
                save_prob.append(y_pred[j[0], j[1]])
            remove_pairs.append(i[save_prob.index(min(save_prob))])
            save_multiplets.append(i[save_prob.index(min(save_prob))])
        pred_pairs = [k for k in pred_pairs if k not in remove_pairs]
        multiplets_bp = multiplets_pairs(pred_pairs)
    save_multiplets = [list(x) for x in set(tuple(x) for x in save_multiplets)]
    assert L == len(pred_pairs) + len(save_multiplets)
    return pred_pairs, save_multiplets


def output_mask(seq, NC=True):
    if NC:
        include_pairs = [
            "AU",
            "UA",
            "GC",
            "CG",
            "GU",
            "UG",
            "CC",
            "GG",
            "AG",
            "CA",
            "AC",
            "UU",
            "AA",
            "CU",
            "GA",
            "UC",
        ]
    else:
        include_pairs = ["AU", "UA", "GC", "CG", "GU", "UG"]
    mask = np.zeros((len(seq), len(seq)))
    for i, base_i in enumerate(seq):
        for j, base_j in enumerate(seq):
            if str(base_i) + str(base_j) in include_pairs:
                mask[i, j] = 1
    return mask


def ct_file_output(pairs, seq, id, save_result_path):

    col1 = np.arange(1, len(seq) + 1, 1)
    col2 = np.array([i for i in seq])
    col3 = np.arange(0, len(seq), 1)
    col4 = np.append(np.delete(col1, 0), [0])
    col5 = np.zeros(len(seq), dtype=int)

    for _, pair in enumerate(pairs):
        col5[pair[0]] = int(pair[1]) + 1
        col5[pair[1]] = int(pair[0]) + 1
    col6 = np.arange(1, len(seq) + 1, 1)
    temp = np.vstack(
        (
            np.char.mod("%d", col1),
            col2,
            np.char.mod("%d", col3),
            np.char.mod("%d", col4),
            np.char.mod("%d", col5),
            np.char.mod("%d", col6),
        )
    ).T

    np.savetxt(
        os.path.join(save_result_path, str(id)) + ".ct",
        (temp),
        delimiter="\t\t",
        fmt="%s",
        header=str(len(seq)) + "\t\t" + str(id) + "\t\t" + "SPOT-RNA output\n",
        comments="",
    )

    return


def lone_pair(pairs):
    lone_pairs = []
    pairs.sort()
    for _, pair in enumerate(pairs):
        if ([pair[0] - 1, pair[1] + 1] not in pairs) and (
            [pair[0] + 1, pair[1] - 1] not in pairs
        ):
            lone_pairs.append(pair)

    return lone_pairs


def sigmoid(x):
    return 1 / (1 + np.exp(-np.array(x, dtype=np.float32)))


def prob_to_secondary_structure(ensemble_outputs, label_mask, seq, Threshold=0.335):
    mask = output_mask(seq)
    inds = np.where(label_mask == 1)

    y_pred = np.zeros(label_mask.shape)

    for i in range(len(inds[0])):
        y_pred[inds[0][i], inds[1][i]] = ensemble_outputs[inds[0][i], inds[1][i]]

    y_pred = np.multiply(y_pred, mask)

    tri_inds = np.triu_indices(y_pred.shape[0], k=1)

    out_pred = y_pred[tri_inds]
    outputs = out_pred[:, None]
    seq_pairs = [
        [
            tri_inds[0][j],
            tri_inds[1][j],
            "".join([seq[tri_inds[0][j]], seq[tri_inds[1][j]]]),
        ]
        for j in range(tri_inds[0].shape[0])
    ]

    outputs_T = np.greater_equal(outputs, Threshold)
    pred_pairs = [pair for pair_idx, pair in enumerate(seq_pairs) if outputs_T[pair_idx]]
    pred_pairs = [i[:2] for i in pred_pairs]
    pred_pairs, save_multiplets = multiplets_free_bp(pred_pairs, y_pred)

    watson_pairs, wobble_pairs, noncanonical_pairs = type_pairs(pred_pairs, seq)
    lone_bp = lone_pair(pred_pairs)

    tertiary_bp = save_multiplets + noncanonical_pairs + lone_bp
    tertiary_bp = [list(x) for x in set(tuple(x) for x in tertiary_bp)]

    str_tertiary = []
    for i, pair in enumerate(tertiary_bp):
        if i == 0:
            str_tertiary += (
                "(" + str(pair[0] + 1) + "," + str(pair[1] + 1) + '):color=""#FFFF00""'
            )
        else:
            str_tertiary += (
                ";(" + str(pair[0] + 1) + "," + str(pair[1] + 1) + '):color=""#FFFF00""'
            )

    tertiary_bp = "".join(str_tertiary)

    return pred_pairs


def spot_rna_structure_extraction(
    weights: np.ndarray,
    seq: str,
    sigmoid_required: bool = False,
    Threshold: float = 0.335,
) -> np.ndarray:
    """
    Extracts RNA secondary structure using the SPOT-RNA method.

    This method optionally applies a sigmoid to the input weight matrix to obtain a
    probability matrix, then uses masking strategies and a threshold to select valid base pairs.

    Args:
        seq (str): RNA sequence string.
        weights (np.ndarray): Raw pairwise weight matrix of shape (n, n).
        sigmoid_required (bool): If True, applies sigmoid to `weights` to convert to probabilities (set to False when probabilities are already provided).
        Threshold (float): Threshold for selecting base pairs based on probability.

    Returns:
        np.ndarray: Adjacency matrix of shape (n, n) representing predicted base pairs.
                    A 1 at (i, j) indicates a predicted base pair between base i and j.
    """
    prob_mat = weights

    assert np.all(
        np.isclose(prob_mat, np.transpose(prob_mat))
    ), "Weight matrix must be symmetric!"

    if sigmoid_required:
        prob_mat = sigmoid(weights)

    seq_len = len(seq)
    one_hot_feat = one_hot(seq)
    label_mask = l_mask(one_hot_feat, seq_len)

    pairs = prob_to_secondary_structure(prob_mat, label_mask, seq, Threshold=Threshold)

    res_adj_mat = pairs_to_adj_mat(pairs, len(seq))

    return res_adj_mat
