"""Write Member 1's experiment-log entries from a Kaggle run's summary.json. Owner: Member 1.

Usage:
    python make_entries.py --summary path/to/m7_results/summary.json --version v1 [--lb 0.351] [--date 2026-11-28]

One entry per architecture (experiments/entries/YYYY-MM-DD_member1_<model_id>.<version>.yaml). Both
architectures go into the same Kaggle submission, so they share its leaderboard score; val_mrr is each
architecture's own first-stage validation MRR@25, and the notes give the fused and reranked numbers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODELS = {
    "m1_fp": ("fingerprint_mlp.arch1_mlp", "Arch 1: fingerprint MLP on fragment + neutral-loss channels with mass "
                                          "defects, Bernoulli log-likelihood scoring"),
    "m2_clip": ("fingerprint_mlp.arch2_mlp_adduct_ce", "Arch 2: FiLM-conditioned contrastive MLP (adduct, collision "
                                                      "energy, instrument, ion mode), same-mass hard negatives"),
}


def entries(summary, version, lb, date):
    m1 = summary.get("member1", {})
    first = m1.get("first_stage_val_MRR", {})
    val = summary.get("validation", {})
    reranked = next((val[k]["balanced"] for k in ("reranked", "reranked+syn") if k in val), None)
    rerank = summary.get("rerank", {})
    ablation = {r["features"]: r["balanced_MRR"] for r in rerank.get("ablation", [])}
    team = first.get(m1.get("fuse_base"))
    notes = (f"casmi-split-v1 balanced MRR@25. Own first stage {{own}}; team first stage {team}; "
             f"fused with Member 1 weights {m1.get('fuse_weights')} -> {m1.get('fused_val_MRR')}; "
             f"reranker features used: {rerank.get('features')} "
             f"(+ member 1 MLPs {ablation.get('+ member 1 MLPs')} vs + contrastive transformer "
             f"{ablation.get('+ contrastive transformer')}); reranked {reranked}. "
             f"Submission: {summary.get('submit')}, runtime {summary.get('runtime_min')} min on Kaggle 2x T4. "
             "Pipeline: Member 7's v10 + Member 1's two MLPs (one submission for both).")
    out = []
    for name, (model_id, change) in MODELS.items():
        if name not in first:
            continue
        out.append({"date": date, "member": 1, "model_id": model_id, "version": version, "change": change,
                    "val_mrr": first[name], "lb_score": lb, "submitted": lb is not None,
                    "notes": notes.format(own=first[name])})
    return out


def to_yaml(e):
    def q(v):
        return "null" if v is None else (json.dumps(v) if isinstance(v, str) else str(v).lower()
                                         if isinstance(v, bool) else str(v))
    return "".join(f"{k}: {q(v)}\n" for k, v in e.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--lb", type=float, default=None)
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "entries")
    a = ap.parse_args(argv)
    summary = json.loads(a.summary.read_text(encoding="utf-8"))
    for e in entries(summary, a.version, a.lb, a.date):
        path = a.out_dir / f"{a.date}_member1_{e['model_id']}.{a.version}.yaml"
        path.write_text(to_yaml(e), encoding="utf-8")
        print(f"wrote {path} (val {e['val_mrr']}, LB {e['lb_score']})")


if __name__ == "__main__":
    main()
