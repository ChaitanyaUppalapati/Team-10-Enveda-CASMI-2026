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
