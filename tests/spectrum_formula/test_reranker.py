"""Tests for the library-free reranker helpers (numpy/pandas only). Owner: Member 4."""

import numpy as np
import pandas as pd
from sf_common import reranker as RR


def _table(n):
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"key": [f"K{i}" for i in range(n)], "formula": ["C6H12O6" if i % 2 else "H12C6O6" for i in range(n)],
         "logit": np.sort(rng.normal(size=n))[::-1], "pubmed": rng.integers(0, 50, size=n).astype(float),
         "coconut": rng.random(n) < 0.3, "ppm": rng.normal(size=n),
         "base": np.arange(n, 0, -1, dtype=float)}  # fmt: skip
    )


COUNTS = {"pubchem": {"C6H12O6": 1000}, "coconut": {"C6H12O6": 10}}


def test_canon_formula_ignores_element_order():
    assert RR.canon_formula("C6H12O6") == RR.canon_formula("H12C6O6") == "C6H12O6"
    assert RR.canon_formula("CH4O") == "C1H4O1"


def test_features_have_fixed_shape_and_pad_with_minus_one():
    x = RR.features(_table(7), 0.0, COUNTS)
    assert x.shape == (RR.SHORT, len(RR.FEATURES))
    assert (x[7:] == -1.0).all() and np.isfinite(x).all()
    assert x[:7, RR.FEATURES.index("f_size")].min() >= 1  # isomers are grouped across formula spellings


class _Reverse:
    def predict(self, x):
        return -np.arange(len(x), dtype=float)[::-1]  # rewards the LAST row


def test_rerank_tables_reorders_the_head_and_keeps_the_tail():
    n = RR.SHORT + 5
    out = RR.rerank_tables({"m": _table(n)}, [_Reverse()], 0.0, COUNTS)["m"]
    assert out.key.iloc[0] == f"K{RR.SHORT - 1}"  # last head row moved to the front
    assert out.key.tolist()[RR.SHORT :] == [f"K{i}" for i in range(RR.SHORT, n)]  # tail keeps its order
    assert sorted(out.key) == sorted(f"K{i}" for i in range(n))
