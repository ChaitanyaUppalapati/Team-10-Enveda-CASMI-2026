"""Tests for the PubChem funnel helpers. Owner: Member 4."""

import importlib.util

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sf_common import pubchem_funnel as PF

from casmi.candidates.pubchem_index import MassIndex


def test_fetch_windows_collects_each_molecules_candidates(tmp_path):
    df = pd.DataFrame(
        {
            "cid": [1, 2, 3, 4],
            "mass": [150.0, 200.0, 200.001, 300.0],
            "formula": ["a", "b", "c", "d"],
            "pubmed": np.array([0, 5, 7, 1], dtype=np.int32),
            "smiles": ["C", "CC", "CCC", "CCCC"],
        }
    )
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp_path / "i.parquet", row_group_size=2)
    got = PF.fetch_windows(MassIndex(tmp_path / "i.parquet"), {"m1": 200.0, "m2": 999.0, "m3": 300.0}, ppm=10.0)
    assert sorted(got["mol"].unique()) == ["m1", "m3"]  # m2 has no candidates
    assert got[got["mol"] == "m1"]["cid"].tolist() == [2, 3]


def test_merge_by_key_sums_pubmed_across_stereoisomers_and_keeps_flags():
    a = pd.DataFrame(
        {"key": ["AAAAAAAAAAAAAA", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], "logit": [1.0, 1.0, 2.0], "pubmed": [3, 4, 0]}
    )
    b = pd.DataFrame(
        {
            "key": ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "logit": [2.0, 0.5],
            "coconut": [True, True],
            "library": [False, True],
        }
    )
    m = PF.merge_by_key([a, b]).set_index("key")
    assert (
        m.loc["AAAAAAAAAAAAAA", "pubmed"] == 7
        and m.loc["BBBBBBBBBBBBBB", "coconut"]
        and m.loc["CCCCCCCCCCCCCC", "library"]
    )
    assert len(m) == 3 and not m.loc["AAAAAAAAAAAAAA", "coconut"]


@pytest.mark.skipif(importlib.util.find_spec("rdkit") is None, reason="requires the chem extra (rdkit)")
def test_key_and_fingerprint_matches_known_keys_and_flags_bad_smiles():
    keys, bits = PF.key_and_fingerprint(
        ["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "not smiles", "CC(=O)Oc1ccccc1C(=O)O"], n_bits=256, workers=1
    )
    assert keys.tolist() == ["RYYVLZVUVIJVGH", "", "BSYNRYMUTXBXSQ"]
    assert bits.shape == (3, 32) and bits[0].any() and not bits[1].any()


def test_ensemble_logits_average_the_models_scaled_cosines():
    torch = pytest.importorskip("torch")
    from sf_common import contrastive as C

    cfg = {
        "data": {"bin_width": 1.0, "neutral_loss": False},
        "model": {"d": 8, "spec_dim": 16, "hidden": 32, "mol_hidden": 32, "meta_dim": 4},
    }
    models = [C.build_model(cfg, n_bits=64).eval() for _ in range(2)]
    bits = np.packbits(np.random.default_rng(0).integers(0, 2, size=(5, 64), dtype=np.uint8), axis=1)
    embs = [np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]]
    got = PF.ensemble_logits(models, embs, [10.0, 20.0], bits, "cpu", batch=2)  # batch smaller than n: checks the loop
    expected = []
    with torch.no_grad():
        x = torch.from_numpy(np.unpackbits(bits, axis=1).astype(np.float32))
        for m, e, s in zip(models, embs, [10.0, 20.0], strict=True):
            expected.append(s * (m.encode_molecule(x) @ torch.from_numpy(e)).numpy())
    np.testing.assert_allclose(got, np.mean(expected, axis=0), atol=1e-5)
