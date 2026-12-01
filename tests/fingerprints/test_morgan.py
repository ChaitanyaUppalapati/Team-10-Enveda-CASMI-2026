"""Member 1: Morgan fingerprint targets (skipped without RDKit; install with .[chem])."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi.fingerprints import morgan  # noqa: E402


def test_fingerprint_bits_and_bad_smiles():
    fp = morgan.morgan_fingerprint("CCO")
    assert fp.dtype == np.uint8 and fp.shape == (2048,) and 0 < fp.sum() < 20
    assert set(np.unique(fp)) <= {0, 1}
    assert not morgan.morgan_fingerprint("not a smiles").any()
    assert morgan.morgan_fingerprint("c1ccccc1O", n_bits=512).shape == (512,)


def test_compute_save_load_roundtrip(tmp_path):
    df = pd.DataFrame({"inchikey14": ["BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                       "smiles": ["c1ccccc1O", "CCO", "c1ccccc1O", "xx"]})
    mat, idx = morgan.compute_targets(df)
    assert list(idx.inchikey14) == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]
    assert list(idx.parsed) == [True, True, False] and mat.shape == (3, 2048)
    assert (mat[0] == morgan.morgan_fingerprint("CCO")).all()
    morgan.save_targets(mat, idx, tmp_path)
    m2, i2 = morgan.load_targets(tmp_path)
    assert (m2 == mat).all() and list(i2.inchikey14) == list(idx.inchikey14)
    with pytest.raises(ValueError):
        morgan.compute_targets(df[["smiles"]])


def test_each_configuration_keeps_its_own_index(tmp_path):
    # Regression: a second build (other size, other data) in the same directory used to overwrite the
    # shared index.parquet, so the first matrix came back under the second build's InChIKey14s.
    ethanol = pd.DataFrame({"inchikey14": ["LFQSCWFLJHTTHZ"], "smiles": ["CCO"]})
    benzene = pd.DataFrame({"inchikey14": ["UHOVQNZJYSORNB"], "smiles": ["c1ccccc1"]})
    morgan.save_targets(*morgan.compute_targets(ethanol, n_bits=2048), tmp_path, n_bits=2048)
    morgan.save_targets(*morgan.compute_targets(benzene, n_bits=512), tmp_path, n_bits=512)
    m_big, i_big = morgan.load_targets(tmp_path, n_bits=2048)
    m_small, i_small = morgan.load_targets(tmp_path, n_bits=512)
    assert list(i_big.inchikey14) == ["LFQSCWFLJHTTHZ"] and list(i_small.inchikey14) == ["UHOVQNZJYSORNB"]
    assert (m_big[0] == morgan.morgan_fingerprint("CCO", n_bits=2048)).all()
    assert (m_small[0] == morgan.morgan_fingerprint("c1ccccc1", n_bits=512)).all()
    assert morgan.target_paths(tmp_path, n_bits=2048)[1] != morgan.target_paths(tmp_path, n_bits=512)[1]
