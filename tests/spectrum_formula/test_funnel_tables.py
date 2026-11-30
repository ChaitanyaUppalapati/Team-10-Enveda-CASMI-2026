"""Tests for the shortlist tables, rankings and mixed-size scoring of the PubChem funnel. Owner: Member 4."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sf_common import pubchem_funnel as PF


def _proto():
    pool = pd.DataFrame(
        {"key": ["P1", "P2", "P3"], "smiles": ["C", "CC", "CCC"], "mass": [16.0, 30.0, 44.0],
         "formula": ["a", "b", "c"], "n_ref": [1, 0, 0]}  # fmt: skip
    )
    cp = SimpleNamespace(fill_to_k=lambda idx, pmass, mass: np.array([0, 1, 2]))
    return SimpleNamespace(cp=cp, pool=pool, key_index=pd.Series(np.arange(3), index=pool.key.to_numpy()))


def _table(keys, smiles):
    return pd.DataFrame({"key": keys, "smiles": smiles, "mass": [10.0 + i for i in range(len(keys))]})


def test_rankings_index_into_the_extended_pool_of_the_same_call():
    proto = _proto()
    tables = {"m1": _table(["X1", "P2", "X2"], ["N", "CC", "NN"]), "m2": _table(["X3", "P1"], ["NNN", "C"])}
    ranks, pool = PF.rankings_from_tables(proto, tables, top=3)
    assert [pool.key[i] for i in ranks["m1"]] == ["X1", "P2", "X2"]
    assert [pool.smiles[i] for i in ranks["m1"]] == ["N", "CC", "NN"]
    assert [pool.key[i] for i in ranks["m2"][:2]] == ["X3", "P1"]  # short list, padded to 3 with pool structures
    assert len(ranks["m2"]) == 3 and len(set(ranks["m2"])) == 3


def test_a_ranking_is_only_valid_with_the_pool_of_its_own_call():
    """Regression: a ranking written with the other call's pool mapped PubChem-only structures to wrong SMILES."""
    proto = _proto()
    flat = {"m1": _table(["X1", "P2", "X2"], ["N", "CC", "NN"])}
    reranked = {"m1": _table(["X2", "X1", "P2"], ["NN", "N", "CC"])}
    _, flat_pool = PF.rankings_from_tables(proto, flat, top=3)
    rr_ranks, rr_pool = PF.rankings_from_tables(proto, reranked, top=3)
    assert [rr_pool.smiles[i] for i in rr_ranks["m1"]] == ["NN", "N", "CC"]
    assert [flat_pool.smiles[i] for i in rr_ranks["m1"]] != ["NN", "N", "CC"]  # the old bug: another call's pool


def test_model_logits_support_models_with_different_fingerprint_sizes():
    torch = pytest.importorskip("torch")
    from sf_common import contrastive as C

    cfg = {
        "data": {"bin_width": 1.0, "neutral_loss": False},
        "model": {"d": 8, "spec_dim": 16, "hidden": 32, "mol_hidden": 32, "meta_dim": 4},
    }
    models = [C.build_model(cfg, n_bits=n).eval() for n in (64, 128)]
    assert [m.n_bits for m in models] == [64, 128]
    rng = np.random.default_rng(0)
    bits = {n: np.packbits(rng.integers(0, 2, size=(5, n), dtype=np.uint8), axis=1) for n in (64, 128)}
    embs = [np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]]
    got = PF.model_logits(models, embs, [10.0, 20.0], bits, "cpu", batch=2)
    assert got.shape == (2, 5)
    with torch.no_grad():
        for k, (m, e, s) in enumerate(zip(models, embs, [10.0, 20.0], strict=True)):
            x = torch.from_numpy(np.unpackbits(bits[m.n_bits], axis=1).astype(np.float32))
            np.testing.assert_allclose(got[k], s * (m.encode_molecule(x) @ torch.from_numpy(e)).numpy(), atol=1e-5)
    np.testing.assert_allclose(PF.ensemble_logits(models, embs, [10.0, 20.0], bits, "cpu"), got.mean(axis=0), atol=1e-6)
