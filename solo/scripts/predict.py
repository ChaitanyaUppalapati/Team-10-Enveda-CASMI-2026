"""Inference: test.parquet -> submission.csv with the full candidate pool, full library, S3 and the reranker.

Runs locally or in the offline Kaggle notebook. Everything heavy is precomputed and read from
``--artifacts`` (built by ``scripts/package_artifacts.py``):

    pool.parquet         full candidate table (training structures + COCONUT + PubChemLite), one row per key
    fp_all.npz           packed Morgan fingerprints for every pool key
    library_v1.npz       binned library spectra (row -> key, mode)
    s3/<name>/model.pt   one or more S3 models (logits are averaged)
    ranker.txt           LightGBM reranker

Molecules whose window is empty fall back to a wider mass window, then to placeholder SMILES, so the file
always has 25 guesses per molecule.
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):  # packaged / repo layout
    sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from casmi_solo.baselines import Library, Pool  # noqa: E402
from casmi_solo.chem import neutral_mass  # noqa: E402
from casmi_solo.fpmodel import FPNet  # noqa: E402
from casmi_solo.fptrain import get_device, predict, query_features  # noqa: E402
from casmi_solo.rerank import FEATURES, molecule_features  # noqa: E402
from casmi_solo.scorer import TOP_K, write_submission  # noqa: E402
from casmi_solo.spectra import table_to_csr  # noqa: E402


def demote_synthetic(top: list[str], tier_of: dict[str, int]) -> list[str]:
    """v2 synthetic-library rule inside one top-25 list (nothing is dropped, order kept within groups).

    Tier 2 (enveda-180, not natural) goes to the end, rank 1 included. Tier 1 (other non-natural training
    structures) goes after the unflagged ones on ranks 2-25. See solo/scripts/add_syn_tier.py.
    """
    if not top:
        return top
    head = [top[0]] if tier_of.get(top[0], 0) < 2 else []
    rest = top[len(head):]
    return (head + [k for k in rest if tier_of.get(k, 0) == 0] + [k for k in rest if tier_of.get(k, 0) == 1]
            + [k for k in top if tier_of.get(k, 0) == 2])


def load_library(path: Path) -> Library:
    z = np.load(path, allow_pickle=True)
    m = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return Library(m, z["row_id"], z["key"], z["mode"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("submission.csv"))
    ap.add_argument("--device", default=None, help="cpu / cuda / mps (default: best available)")
    ap.add_argument("--no-demote", action="store_true", help="v1 behaviour: skip the synthetic-library demotion")
    a = ap.parse_args()
    t0 = time.time()
    stamp = lambda msg: print(f"[{(time.time() - t0) / 60:6.1f}m] {msg}", flush=True)  # noqa: E731
    device = torch.device(a.device) if a.device else get_device()
    timings, last = {}, [time.time()]

    def stage(name):
        now = time.time()
        timings[name] = round(now - last[0], 2)
        last[0] = now
    art = a.artifacts

    pool = Pool.from_table(pd.read_parquet(art / "pool.parquet"))
    z = np.load(art / "fp_all.npz", allow_pickle=True)
    fp, fp_index = z["fp"], {k: i for i, k in enumerate(z["keys"])}
    lib = load_library(art / "library_v1.npz")
    models = []
    for p in sorted((art / "s3").glob("*/model.pt")):
        m = FPNet().to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        models.append(m)
    import lightgbm as lgb

    ranker = lgb.Booster(model_file=str(art / "ranker.txt"))
    stage("load_artifacts")
    stamp(f"loaded pool {len(pool.table):,}, library {lib.matrix.shape[0]:,}, {len(models)} S3 model(s) on {device}")

    test = pq.read_table(a.test).to_pandas()
    test["neutral_mass"] = neutral_mass(test.precursor_mz.to_numpy(), test.adduct.to_numpy())
    test["ce_mean"] = test.collision_energy_ev.map(lambda v: float(np.mean(v)) if v is not None and len(v) else np.nan)
    Q = table_to_csr(pq.read_table(a.test, columns=["ms2_mzs", "ms2_normalized_intensities"]),
                     test.precursor_mz.to_numpy())
    prec, feats = query_features(test)
    stage("read_and_bin_test")
    rows = np.arange(len(test))
    logits = np.mean([predict(m, Q, rows, prec, feats, device) for m in models], axis=0)
    modes = (test.ionization_mode.to_numpy() == "positive").astype(np.int8)
    stage("s3_inference")
    stamp(f"test: {test.molecule_id.nunique()} molecules, {len(test)} spectra")

    smiles_of = dict(zip(pool.table.key, pool.table.smiles, strict=True))
    tier_of = None
    if not a.no_demote and "syn_tier" in pool.table:
        t = pool.table.loc[pool.table.syn_tier > 0, ["key", "syn_tier"]]
        tier_of = dict(zip(t.key, t.syn_tier.astype(int), strict=True))
    n_demoted = 0
    out = {}
    for mol, idx in pd.Series(rows).groupby(test.molecule_id.to_numpy()):
        i = idx.to_numpy()
        mass = float(np.nanmedian(test.neutral_mass.to_numpy()[i]))
        ranked = []
        if np.isfinite(mass):
            for ppm in (10.0, 30.0):
                f = molecule_features(mol, mass, pool, lib, Q[i], modes[i], None, logits[i], fp, fp_index, ppm=ppm)
                if len(f):
                    f = f.assign(s=ranker.predict(f[FEATURES])).sort_values("s", ascending=False)
                    ranked = f.key.tolist()
                    if len(ranked) >= TOP_K:
                        break
        top = ranked[:TOP_K]
        if tier_of is not None:
            top = demote_synthetic(top, tier_of)
            n_demoted += int(tier_of.get(ranked[0], 0) == 2) if ranked else 0
        out[mol] = [smiles_of[k] for k in top]
    stage("candidates_features_rerank")
    if tier_of is not None:
        stamp(f"v2 demotion: {n_demoted} molecules had an enveda-180 synthetic structure at rank 1")
    sub = write_submission(out, test.molecule_id.unique(), a.out)
    stage("write_submission")
    n_full = int((sub.smiles.str.count(";") + 1 == TOP_K).sum())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = rss / (1e9 if sys.platform == "darwin" else 1e6)  # bytes on macOS, KiB on Linux
    report = {"device": str(device), "molecules": int(len(sub)), "spectra": int(len(test)), "full_25": n_full,
              "seconds": timings, "total_seconds": round(time.time() - t0, 2), "peak_rss_gb": round(peak_gb, 2)}
    a.out.with_suffix(".timings.json").write_text(json.dumps(report, indent=2))
    stamp(f"wrote {a.out}: {len(sub)} molecules, {n_full} with {TOP_K} guesses | {json.dumps(report)}")


if __name__ == "__main__":
    main()
