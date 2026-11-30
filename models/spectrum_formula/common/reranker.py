"""Library-free LightGBM reranker over the PubChem union shortlist. Owner: Member 4.

Input is one molecule's shortlist from ``pubchem_funnel.union_shortlists`` (columns key, formula, logit, pubmed,
coconut, ppm, base). Features use only the ensemble score, the documentation prior, the recentred mass error,
formula-group structure and formula-level counts in PubChem / COCONUT. Library-match features are left out on purpose:
they shift strongly between validation and the hidden test set (adversarial AUC 0.94).

Outcome (Nov 2026): offline cross-fit +0.04, but on the Kaggle board the corrected file scored 0.171 against 0.248
for the same shortlist ranked by the flat prior, so this module is NOT part of the final submission. It is kept as the
code behind that experiment (see the experiment log); the trained boosters are not committed.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

SHORT = 150  # rerank depth
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
FEATURES = [
    "logit", "lpm", "coco",  # score, ln(1 + PubMed), in COCONUT
    "ppm_c_abs",  # |mass error - per-source offset|
    "f_size", "f_rank", "f_gap", "f_post", "f_maxgap",  # formula-group structure of the ensemble scores
    "fp_pc", "fp_coco", "fp_share", "fp_nococo",  # formula-level counts: PubChem, COCONUT, ratio, absent from COCONUT
]  # fmt: skip


def canon_formula(formula: str) -> str:
    """Element-sorted formula string ('C6H12O6' and 'H12C6O6' agree)."""
    counts: dict[str, int] = {}
    for element, n in _TOKEN.findall(formula):
        counts[element] = counts.get(element, 0) + (int(n) if n else 1)
    return "".join(f"{e}{counts[e]}" for e in sorted(counts))


def formula_counts(pubchem_index_path: str, coconut_path: str) -> dict:
    """``{"pubchem": {formula: n}, "coconut": {formula: n}}`` by canonical formula (the PubChem index: ~120M rows)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    vc = pc.value_counts(pq.read_table(pubchem_index_path, columns=["formula"]).column("formula").combine_chunks())
    pubchem = pd.Series(vc.field("counts").to_numpy(), index=[canon_formula(f) for f in vc.field("values").to_pylist()])
    coconut = pd.read_parquet(coconut_path, columns=["formula"]).formula.astype(str).map(canon_formula).value_counts()
    return {"pubchem": pubchem.groupby(level=0).sum().to_dict(), "coconut": coconut.to_dict()}


def shortlist_offset(tables: list[pd.DataFrame]) -> float:
    """Median mass error (ppm) of each molecule's best candidate: the instrument offset to recentre by."""
    return float(np.median([t.sort_values("base", ascending=False, kind="stable").ppm.iloc[0] for t in tables]))


def features(table: pd.DataFrame, offset: float, counts: dict) -> np.ndarray:
    """``(SHORT, len(FEATURES))`` matrix for one molecule; padded rows are -1, the real rows number ``len(table)``."""
    t = table.sort_values("base", ascending=False, kind="stable").head(SHORT).reset_index(drop=True)
    n = len(t)
    logit = t.logit.to_numpy(np.float64)
    f = {"logit": logit, "lpm": np.log1p(t.pubmed.to_numpy(np.float64)), "coco": t.coconut.astype(float).to_numpy()}
    f["ppm_c_abs"] = np.abs(t.ppm.to_numpy(np.float64) - offset)
    formula = t.formula.astype(str).to_numpy()
    group = pd.Series(logit).groupby(formula)
    soft = np.exp(logit - logit.max())
    soft /= soft.sum()
    f["f_size"] = group.transform("size").to_numpy(np.float64)
    f["f_rank"] = group.rank(ascending=False, method="min").to_numpy()
    f["f_gap"] = logit - group.transform("max").to_numpy()
    f["f_post"] = pd.Series(soft).groupby(formula).transform("sum").to_numpy()
    f["f_maxgap"] = group.transform("max").to_numpy() - logit.max()
    canon = [canon_formula(x) for x in formula]
    pc = np.array([counts["pubchem"].get(c, 0) for c in canon], dtype=np.float64)
    co = np.array([counts["coconut"].get(c, 0) for c in canon], dtype=np.float64)
    f["fp_pc"], f["fp_coco"] = np.log1p(pc), np.log1p(co)
    f["fp_share"], f["fp_nococo"] = np.log((co + 1) / (pc + 1)), (co == 0).astype(np.float64)
    out = np.full((SHORT, len(FEATURES)), -1.0, dtype=np.float32)
    out[:n] = np.nan_to_num(np.stack([f[c] for c in FEATURES], axis=1), nan=-1.0)
    return out


def rerank_tables(tables: dict, boosters: list, offset: float, counts: dict) -> dict:
    """Reorder every molecule's shortlist by the mean booster score; the tail beyond ``SHORT`` keeps its order."""
    out = {}
    for mol, table in tables.items():
        t = table.sort_values("base", ascending=False, kind="stable").reset_index(drop=True)
        n = min(len(t), SHORT)
        if n < 2:
            out[mol] = t
            continue
        x = features(t, offset, counts)[:n]
        score = np.mean([b.predict(x) for b in boosters], axis=0)
        head = t.iloc[:n].iloc[np.argsort(-score, kind="stable")]
        out[mol] = pd.concat([head, t.iloc[n:]], ignore_index=True)
    return out
