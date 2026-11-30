"""Tests for the test-molecule network (NumPy only, runs on CI). Owner: Member 4."""

import numpy as np
from sf_common import network as N


def _unit(rows):
    a = np.asarray(rows, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _fp(rows):
    return np.packbits(np.asarray(rows, dtype=np.uint8), axis=1)


def test_neighbor_graph_links_close_molecules_only_and_weights_by_power():
    emb = _unit([[1, 0], [0.99, 0.14], [0, 1]])
    g = N.neighbor_graph(["a", "b", "c"], emb, k=2, tau=0.8, power=4)
    assert [n for n, _ in g["a"]] == ["b"] and g["c"] == []  # c is far from both: no edge
    assert abs(g["a"][0][1] - float(emb[0] @ emb[1]) ** 4) < 1e-5


def test_neighbor_graph_handles_single_molecule_and_small_k():
    assert N.neighbor_graph(["a"], _unit([[1, 0]])) == {"a": []}
    g = N.neighbor_graph(["a", "b"], _unit([[1, 0], [1, 0]]), k=5, tau=0.5)
    assert [n for n, _ in g["a"]] == ["b"]


def test_network_scores_favour_candidates_similar_to_the_neighbours_top_candidates():
    # pool structures 0..3 as 8-bit fingerprints; m's candidates are [0, 1, 2]; its neighbour's best candidate is 3
    bits = [[1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]]
    pool = _fp(bits)
    rankings = {"m": [0, 1, 2], "n": [3, 0, 1]}
    graph = {"m": [("n", 1.0)], "n": []}
    scores = N.network_scores(rankings, graph, pool, top_k=3, neighbor_top=1)
    assert scores["m"].argmax() == 0 and scores["m"][0] > scores["m"][1]  # candidate 0 overlaps candidate 3 most
    assert np.all(scores["n"] == 0)


def test_rerank_flips_with_a_strong_signal_is_identity_without_one_and_locks_rank_one():
    rankings = {"m": [10, 11, 12, 13]}
    strong = {"m": np.array([0.0, 0.0, 0.0, 5.0], dtype=np.float32)}
    flipped = N.rerank(rankings, strong, lam=5.0, top_k=4)["m"]
    assert flipped[0] == 13 and sorted(flipped) == [10, 11, 12, 13]
    assert N.rerank(rankings, strong, lam=0.0, top_k=4)["m"] == [10, 11, 12, 13]
    assert N.rerank(rankings, {"m": np.zeros(4, dtype=np.float32)}, lam=5.0, top_k=4)["m"] == [10, 11, 12, 13]
    locked = N.rerank(rankings, strong, lam=5.0, top_k=4, lock_top=1)["m"]
    assert locked[0] == 10 and locked[1] == 13


def test_rerank_keeps_candidates_beyond_top_k_in_place():
    rankings = {"m": [1, 2, 3, 4, 5]}
    out = N.rerank(rankings, {"m": np.array([0.0, 0.0, 9.0], dtype=np.float32)}, lam=9.0, top_k=3)["m"]
    assert out[3:] == [4, 5] and sorted(out[:3]) == [1, 2, 3]


def test_apply_network_is_off_without_a_weight():
    r = {"m": [1, 2]}
    fp = _fp([[1, 0, 0, 0, 0, 0, 0, 0]] * 3)
    assert N.apply_network(r, ["m"], _unit([[1, 0]]), fp, {"weight": 0.0}) is r
