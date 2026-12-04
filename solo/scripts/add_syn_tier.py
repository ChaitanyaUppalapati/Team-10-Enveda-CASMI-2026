"""Add a ``syn_tier`` column to the packaged pool for the synthetic-library demotion (v2).

The hidden test comes from biological extracts, but the largest training library, enveda-180, is a synthetic
drug-like library. Rankers trained on it favour its chemistry, so at test time we push its structures down:

  tier 2 (A): enveda-180 structures that are not natural products (not in COCONUT, not an NP example)
  tier 1 (B): other training structures that are not natural products
  tier 0    : everything else

The rule comes from Member 7's notebooks (v9/v10, credited there to a public Kaggle notebook). It cannot be tuned
on validation, where many answers are enveda-180 structures, so it is a fixed domain rule.

Usage: python solo/scripts/add_syn_tier.py --artifacts data/kaggle_artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=REPO / "data" / "kaggle_artifacts")
    ap.add_argument("--interim", type=Path, default=REPO / "data" / "interim")
    a = ap.parse_args()

    meta = pd.read_parquet(a.interim / "meta.parquet", columns=["ingest_lib", "inchikey14"])
    key_of = pd.read_parquet(a.interim / "structures.parquet", columns=["inchikey14", "key"])
    meta = meta.merge(key_of, on="inchikey14", how="left")
    lib = meta.ingest_lib.astype(str)
    e180 = set(meta.loc[lib == "enveda-180", "key"].dropna())
    npx = set(meta.loc[lib == "enveda-np-examples", "key"].dropna())

    path = a.artifacts / "pool.parquet"
    pool = pd.read_parquet(path)
    natural = (pool.in_coconut.fillna(0) > 0) | pool.key.isin(npx)
    in_train = pool.in_train.fillna(0) > 0
    tier = np.zeros(len(pool), dtype=np.int8)
    tier[(in_train & ~natural).to_numpy()] = 1
    tier[(pool.key.isin(e180) & ~natural).to_numpy()] = 2
    pool["syn_tier"] = tier
    pool.to_parquet(path, index=False)
    print(pd.Series(tier).value_counts().sort_index().rename("structures per syn_tier"))


if __name__ == "__main__":
    main()
