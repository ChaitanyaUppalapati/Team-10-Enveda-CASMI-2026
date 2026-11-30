"""Build Member 1's offline Kaggle notebook. Owner: Member 1.

It starts from Member 7's v10 notebook (``models/spectra_pooling/notebooks/pooling_kaggle_v10.ipynb``, LB 0.343, the
team's best pipeline: candidate pool, Member 3's ResidualMLP, the contrastive transformer, the line-up reranker and
the synthetic-library penalty) and adds Member 1's two architectures (``common/m1_models.py``):

  * a training cell after Stage A: Architecture 1 (fingerprint MLP) and Architecture 2 (conditioned contrastive
    MLP), one per GPU in parallel;
  * a scoring cell after the transformer: both as first stages on their own, then fused with the team's first stage
    (weights chosen on validation);
  * reranker features: Architecture 1's log-likelihood and Architecture 2's similarity, relative to each line-up,
    as their own ablation step ("+ member 1 MLPs"), kept only if they win on validation.

It also fixes one line in Member 7's ``full.train_pool``: with ``score_fn`` the best epoch was tracked by BCE instead of
validation MRR, so the last epoch was kept.

Usage:
    python build_m1_notebook.py --base path/to/pooling_kaggle_v10.ipynb --out m1_kaggle_v1.ipynb [--smoke]
        [--env KEY=VALUE ...] [--variant m3]

``--smoke`` writes a short end-to-end check (small validation, one epoch everywhere, ~30-40 min on Kaggle).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "common" / "m1_models.py"

HEADER = """# Member 1: CASMI on Kaggle, two MLP architectures added to the team pipeline (offline, 2x T4)

**Owner:** Member 1. Built by `models/fingerprint_mlp/notebooks/build_m1_notebook.py`.

**Base pipeline (credited):** Member 7's v10 notebook (LB 0.343): COCONUT + PubChemLite candidate pool, Member 3's
ResidualMLP, Member 7's contrastive peak transformer, line-up reranker and synthetic-library penalty. Member 7's v10
credits two ideas from public CASMI 2026 notebooks (the enveda-180 demotion and a PubChem documentation prior, off).

**Member 1's additions** (`common/m1_models.py`):
- **Architecture 1, fingerprint MLP:** residual MLP on four spectrum channels built from the peaks: fragment intensity
  and *fragment mass defect* (1-Da bins), *neutral-loss* intensity and mass defect. Predicts the 2,048-bit Morgan
  fingerprint (BCE); candidates scored by Bernoulli log-likelihood.
- **Architecture 2, conditioned contrastive MLP:** the same channels through a residual MLP modulated (FiLM) by
  adduct, *collision energy*, instrument and ion mode; gated-attention pooling over a molecule's spectra; trained
  with InfoNCE against same-mass hard negatives plus a fingerprint auxiliary loss.
- Both are used as first stages, fused with the team's first stage (weights chosen on validation), and as reranker
  features (kept only if they win the cross-fitted ablation).

**Attach:** competition data, an RDKit 2026.03.3 cp313 wheel, COCONUT `coconut_csv_lite` (Nov 2026),
PubChemLite exposomics (Sep 2026). Accelerator GPU T4 x2, internet off.
"""

CONFIG = """
# ---- Member 1: Architectures 1 and 2 (env vars override) ----
M1_ON = E("M1", "1") == "1"
M1_A1_KW = {"n_bins": 1000, "nl_bins": 500, "width": int(E("M1_A1_WIDTH", 2048)), "depth": int(E("M1_A1_DEPTH", 4)),
            "dropout": 0.2}
M1_A1_EPOCHS = int(E("M1_A1_EPOCHS", 12))
M1_A1_MAX_MIN = float(E("M1_A1_MAX_MIN", 60))
M1_A2_KW = {"n_bins": 1000, "nl_bins": 500, "width": int(E("M1_A2_WIDTH", 1536)), "depth": int(E("M1_A2_DEPTH", 3)),
            "emb": 256}
M1_A2_EPOCHS = int(E("M1_A2_EPOCHS", 16))
M1_A2_MAX_MIN = float(E("M1_A2_MAX_MIN", 60))
M1_A2_BATCH = int(E("M1_A2_BATCH", 256))
M1_A2_E180_KEEP = float(E("M1_A2_E180_KEEP", 0.5))  # share of synthetic enveda-180 molecules drawn per epoch
M1_A2_NEG = int(E("M1_A2_NEG", 31))  # same-mass hard negatives per molecule
M1_A2_SEEDS = [int(x) for x in E("M1_A2_SEEDS", "0").split(",")]  # more than one seed -> ensemble (mean cosine)
M1_FUSE = [0.0, 0.5, 1.0, 1.5]  # weight grid for each Member 1 model in the fused first stage
print("member 1:", M1_ON, "| arch 1", M1_A1_KW, M1_A1_EPOCHS, "epochs | arch 2", M1_A2_KW, M1_A2_EPOCHS, "epochs,",
      M1_A2_NEG, "negatives, seeds", M1_A2_SEEDS)
"""

SMOKE_ENV = """# ---- SMOKE TEST settings (built with --smoke): small and fast, not for submission ----
os.environ.update({"POOL_N_VAL": "300", "POOL_PER_STRUCTURE": "2", "POOL_ENC_EPOCHS": "1", "POOL_ENC_MAX_MIN": "8",
                   "POOL_POOL_EPOCHS": "1", "POOL_CLIP_EPOCHS": "1", "POOL_CLIP_MAX_MIN": "5",
                   "M1_A1_EPOCHS": "1", "M1_A1_MAX_MIN": "5", "M1_A2_EPOCHS": "1", "M1_A2_MAX_MIN": "5"})
"""

TRAIN_CELL = r'''# ---- Member 1: train Architecture 1 (fingerprint MLP) and 2 (conditioned contrastive MLP) ----
import traceback

from common import m1_models as m1

M1, M1_INFO, M1_FEATS = None, {}, []
try:
    if not M1_ON:
        raise RuntimeError("off (M1=0)")
    pool_mass_m1, pool_keys_m1 = pool.mass.to_numpy(), pool.key.to_numpy()

    def conditions(path, frame):
        """Collision energy and instrument are not in casmi_pipeline's metadata: read them from the parquet."""
        cols = m1.read_row_columns(path, frame.row_id.to_numpy(), ["collision_energy_ev", "instrument_type"])
        ce = pd.to_numeric(pd.Series(cols["collision_energy_ev"]), errors="coerce").to_numpy()
        inst = pd.Series(cols["instrument_type"]).fillna("").astype(str).to_numpy()
        cond = m1.condition_matrix(ce, inst, frame.ionization_mode.astype(str).to_numpy())
        return cond, round(float(np.isfinite(ce).mean()), 3), round(float(cond[:, 2].mean()), 3)

    cond_tr, *info_tr = conditions(TRAIN_PATH, train_rows)
    cond_va, *info_va = conditions(TRAIN_PATH, queries)
    cond_te, *info_te = conditions(test_path, test)
    M1_INFO["collision_energy_known"] = {"train": info_tr[0], "val": info_va[0], "test": info_te[0]}
    M1_INFO["timsTOF_share"] = {"train": info_tr[1], "val": info_va[1], "test": info_te[1]}
    print("member 1 conditions:", M1_INFO)
    va_prec, va_add = queries.precursor_mz.to_numpy(np.float32), cp.adduct_ids(queries.adduct.astype(str))
    te_prec, te_add = test.precursor_mz.to_numpy(np.float32), cp.adduct_ids(test.adduct.astype(str))
    pos_va = queries.assign(pos=np.arange(len(queries))).groupby("molecule_id").pos.apply(np.array)
    m1_val_sets = [pos_va[m] for m in truth.molecule_id]
    m1_val_mass = queries.groupby("molecule_id").neutral_mass.apply(consensus_mass).reindex(truth.molecule_id)
    m1_sel = min(600, len(truth))
    results, errors = {}, {}

    def train_a1(device, train_data):
        try:
            model = m1.FingerprintMLP(**M1_A1_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS)
            model, hist = cp.train_model(model, train_data, val, device, epochs=M1_A1_EPOCHS, batch=512, lr=3e-4,
                                         max_minutes=M1_A1_MAX_MIN, out_path=f"{OUT}/m1_arch1.pt",
                                         log=lambda r: print("arch 1:", r, flush=True))
            model = model.to(device).eval()
            results["a1"] = {"model": model, "hist": hist,
                             "pv": cp.predict_probs(model, va_mz, va_in, va_prec, va_add, device, batch=2048),
                             "pt": cp.predict_probs(model, te_mz, te_in, te_prec, te_add, device, batch=2048)}
        except Exception as e:  # one architecture failing must not stop the other
            traceback.print_exc()
            errors["a1"] = repr(e)[:300]

    a2_runs = {}  # seed -> (model, history)

    def train_a2(device, train_data, seed):
        try:
            spec = {k: train_data[k] for k in ("mz", "intensity", "precursor", "adduct")} | {"cond": cond_tr}
            grp = group_indices(train_rows.inchikey14.to_numpy().astype(str))
            keys_ = sorted(grp)
            keep = np.array([M1_A2_E180_KEEP if k in TIER_A_KEYS else 1.0 for k in keys_])

            def score(model):  # checkpoint criterion: plain contrastive ranking on the first m1_sel molecules
                H = m1.spectrum_vectors(model, va_mz, va_in, va_prec, va_add, cond_va, device)
                q = m1.query_vectors(model, m1_val_sets[:m1_sel], H, device)
                sims = m1.window_cosine(model, pool_fp, pool_mass_m1, m1_val_mass.iloc[:m1_sel], q, device, PPM)
                rank = rank_from_similarity(cp, pool, sims, m1_val_mass.iloc[:m1_sel])
                return float(cp.evaluate(rank, truth.iloc[:m1_sel], pool_keys_m1).loc["balanced", "MRR@25"])

            torch.manual_seed(seed)
            model = m1.ConditionedRetriever(**M1_A2_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS)
            model, hist = m1.train_retriever(model, spec, grp, keys_, key_index, pool_fp, pool_mass_m1, device,
                                             epochs=M1_A2_EPOCHS, batch=M1_A2_BATCH, n_neg=M1_A2_NEG, lr=5e-4,
                                             ppm=PPM, max_minutes=M1_A2_MAX_MIN, seed=seed, keep_prob=keep,
                                             score_fn=score, log=lambda r: print(f"arch 2 seed {seed}:", r, flush=True))
            a2_runs[seed] = (model, hist.assign(seed=seed))
        except Exception as e:
            traceback.print_exc()
            errors[f"a2_seed{seed}"] = repr(e)[:300]

    n_a2 = sum(p.numel() for p in m1.ConditionedRetriever(**M1_A2_KW, n_adducts=cp.N_ADDUCTS,
                                                          fp_bits=cp.FP_BITS).parameters())
    n_a1 = sum(p.numel() for p in m1.FingerprintMLP(**M1_A1_KW, n_adducts=cp.N_ADDUCTS,
                                                    fp_bits=cp.FP_BITS).parameters())
    stamp(f"member 1: arch 1 {n_a1 / 1e6:.1f}M parameters, arch 2 {n_a2 / 1e6:.1f}M x seeds {M1_A2_SEEDS}, "
          f"{len(train_rows):,} training spectra")
    if len(DEVS) >= 2:  # GPU 1: arch 2 seeds 0, 2, ...; GPU 0: arch 1, then arch 2 seeds 1, 3, ...
        def gpu0(train_data):
            train_a1(DEVS[0], train_data)
            for s in M1_A2_SEEDS[1::2]:
                train_a2(DEVS[0], train_data, s)

        def gpu1(train_data):
            for s in M1_A2_SEEDS[0::2]:
                train_a2(DEVS[1], train_data, s)

        threads = [threading.Thread(target=gpu0, args=(data,)), threading.Thread(target=gpu1, args=(data,))]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        train_a1(DEV, data)
        for s in M1_A2_SEEDS:
            train_a2(DEV, data, s)
    if a2_runs:  # several seeds -> one ensemble (mean cosine), on the first seed's GPU
        seeds_ok = sorted(a2_runs)
        d2 = next(a2_runs[seeds_ok[0]][0].parameters()).device
        members = [a2_runs[s][0].to(d2).eval() for s in seeds_ok]
        model2 = members[0] if len(members) == 1 else m1.RetrieverEnsemble(members).to(d2).eval()
        results["a2"] = {"model": model2, "hist": pd.concat([a2_runs[s][1] for s in seeds_ok], ignore_index=True),
                         "Hv": m1.spectrum_vectors(model2, va_mz, va_in, va_prec, va_add, cond_va, d2),
                         "Ht": m1.spectrum_vectors(model2, te_mz, te_in, te_prec, te_add, cond_te, d2)}
        M1_INFO["a2_seeds"] = seeds_ok
        M1_INFO["a2_per_seed_best_val_MRR"] = {str(s): round(float(a2_runs[s][1].val_mrr.max()), 4)
                                               for s in seeds_ok}
    if not results:
        raise RuntimeError(f"both architectures failed: {errors}")
    M1 = results
    os.makedirs(f"{OUT}/m1_artifact", exist_ok=True)
    for name, r in results.items():
        r["hist"].to_csv(f"{OUT}/m7_results/m1_{name}_history.csv", index=False)
        col = "val_MRR@25" if name == "a1" else "val_mrr"
        M1_INFO[f"{name}_best_val_MRR"] = round(float(r["hist"][col].max()), 4) if col in r["hist"] else None
        M1_INFO[f"{name}_epochs"] = int(len(r["hist"]))
    if a2_runs:
        torch.save({"kwargs": {**M1_A2_KW, "n_adducts": cp.N_ADDUCTS, "fp_bits": cp.FP_BITS},
                    "seeds": sorted(a2_runs),
                    "states": [{k: v.cpu() for k, v in a2_runs[s][0].state_dict().items()} for s in sorted(a2_runs)]},
                   f"{OUT}/m1_artifact/arch2_conditioned_retriever.pt")
    M1_INFO.update({"params_M": {"a1": round(n_a1 / 1e6, 2), "a2": round(n_a2 / 1e6, 2)}, "errors": errors})
    print("member 1 training:", M1_INFO)
    stamp("member 1 training done")
except Exception as exc:  # Member 1's models must not cost the run
    traceback.print_exc()
    M1, M1_INFO = None, {"error": repr(exc)[:300]}
    print("MEMBER 1 MODELS SKIPPED:", M1_INFO["error"])
'''

SCORE_CELL = r'''# ---- Member 1: first stages, fusion with the team's first stage (weights chosen on validation) ----
try:
    if M1 is None:
        raise RuntimeError("member 1 models not trained")
    m1_names = []
    if "a1" in M1:
        a1 = M1["a1"]
        a1["mv"], a1["mt"] = m1.mean_probs(a1["pv"], val_sets), m1.mean_probs(a1["pt"], test_sets)
        SIMS[("m1_fp", "val")] = m1.window_loglik(pool_fp, pool_mass_arr, val_mass, a1["mv"], PPM)
        SIMS[("m1_fp", "test")] = m1.window_loglik(pool_fp, pool_mass_arr, test_mass, a1["mt"], PPM)
        m1_names.append("m1_fp")
        M1_FEATS += m1.feature_names("m1_ll")
    if "a2" in M1:
        a2 = M1["a2"]
        d2 = next(a2["model"].parameters()).device
        a2["qv"] = m1.query_vectors(a2["model"], val_sets, a2["Hv"], d2)
        a2["qt"] = m1.query_vectors(a2["model"], test_sets, a2["Ht"], d2)
        SIMS[("m2_clip", "val")] = m1.window_cosine(a2["model"], pool_fp, pool_mass_arr, val_mass, a2["qv"], d2, PPM)
        SIMS[("m2_clip", "test")] = m1.window_cosine(a2["model"], pool_fp, pool_mass_arr, test_mass, a2["qt"], d2,
                                                     PPM)
        m1_names.append("m2_clip")
        M1_FEATS += m1.feature_names("m2_sim")
    for n in m1_names:
        val_rank[n] = ranking(n, "val", BETA, W_EXPL, USE_PC)
        test_rank[n] = ranking(n, "test", BETA, W_EXPL, USE_PC, k=TEST_K)
    base_fs = "fused" if ("fused", "val") in SIMS else tune_on
    for split in ("val", "test"):
        ranking(tune_on, split, 0.0, 0.0, True)  # makes sure the team first stage's window scores exist
        for n in m1_names:
            a, b = SIMS[(base_fs, split)], SIMS[(n, split)]
            assert all(len(a[m][0]) == len(b[m][0]) for m in a), f"window mismatch: {base_fs} vs {n}"

    def mrr_of_name(name):
        return float(cp.evaluate(ranking(name, "val", BETA, W_EXPL, USE_PC), truth, pool_keys).loc["balanced",
                                                                                                   "MRR@25"])

    first = {n: round(mrr_of_name(n), 4) for n in [base_fs] + m1_names}
    grids = [M1_FUSE if n in m1_names else [0.0] for n in ("m1_fp", "m2_clip")]

    def fused_windows(split, w1, w2):
        wins, ws = [SIMS[(base_fs, split)]], [1.0]
        for n, w in (("m1_fp", w1), ("m2_clip", w2)):
            if n in m1_names:
                wins.append(SIMS[(n, split)])
                ws.append(w)
        return m1.zfuse(wins, ws)

    fuse_grid = {}
    for w1 in grids[0]:
        for w2 in grids[1]:
            SIMS[("m1_try", "val")] = fused_windows("val", w1, w2)
            fuse_grid[(w1, w2)] = round(mrr_of_name("m1_try"), 4)
            del SIMS[("m1_try", "val")]
    W1, W2 = max(fuse_grid, key=fuse_grid.get)
    for split in ("val", "test"):
        SIMS[("fused", split)] = fused_windows(split, W1, W2)
    val_rank["fused"] = ranking("fused", "val", BETA, W_EXPL, USE_PC)
    test_rank["fused"] = ranking("fused", "test", BETA, W_EXPL, USE_PC, k=TEST_K)
    M1_INFO.update({"first_stage_val_MRR": first, "fuse_base": base_fs, "fuse_weights": [W1, W2],
                    "fuse_grid": {f"{k[0]},{k[1]}": v for k, v in fuse_grid.items()},
                    "fused_val_MRR": fuse_grid[(W1, W2)]})
    print("member 1 first stages (validation MRR@25):", first)
    print(f"fusion with {base_fs}: weights arch1 {W1}, arch2 {W2} -> {fuse_grid[(W1, W2)]:.4f} "
          f"(grid {M1_INFO['fuse_grid']})")
    stamp("member 1 scoring done")
except Exception as exc:
    traceback.print_exc()
    M1, M1_FEATS = None, []
    M1_INFO["score_error"] = repr(exc)[:300]
    print("MEMBER 1 SCORING SKIPPED:", M1_INFO["score_error"])
'''

RERANK_VEC = '''    M1VEC = None
    if M1 is not None and "a2" in M1 and M1_FEATS:  # Architecture 2 vector of every line-up candidate
        all_m1 = np.concatenate([np.asarray(c) for c in list(cand_val.values()) + list(cand_test.values())])
        M1VEC = m1.molecule_vectors(M1["a2"]["model"], pool_fp, all_m1, next(M1["a2"]["model"].parameters()).device)

'''

RERANK_FEATS = '''            if M1 is not None and M1_FEATS:  # Member 1's scores, relative to line-up and isomers
                parts = [t.reset_index(drop=True)]
                if "a1" in M1:
                    p1 = M1["a1"]["mv" if split == "val" else "mt"][i]
                    ll1 = m1.bernoulli_loglik(p1, np.unpackbits(pool_fp[cand], axis=1))
                    parts.append(m1.lineup_features("m1_ll", ll1, pool_formula[cand]))
                if M1VEC is not None:
                    q1 = M1["a2"]["qv" if split == "val" else "qt"][i]
                    parts.append(m1.lineup_features("m2_sim", M1VEC[1][np.searchsorted(M1VEC[0], cand)] @ q1,
                                                    pool_formula[cand]))
                t = pd.concat(parts, axis=1)
'''

RERANK_SETS = '''    if M1 is not None and M1_FEATS:
        sets["+ member 1 MLPs"] = rr.ALL_FEATURES + (rr.CLIP_FEATURES if CLIP is not None else []) + M1_FEATS
'''


def code(src):
    lines = src.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def replace_once(text, old, new, where):
    if text.count(old) != 1:
        raise SystemExit(f"{where}: expected exactly one match for {old[:60]!r}, found {text.count(old)}")
    return text.replace(old, new)


def env_cell(env):
    """Settings baked into the notebook (Kaggle batch runs take no environment variables)."""
    body = ",\n                   ".join(f"{k!r}: {v!r}" for k, v in env.items())
    return f"# ---- Member 1 run settings (built with --env) ----\nos.environ.update({{{body}}})\n"


HEADER_M3 = """# Member 1: CASMI on Kaggle, Architecture 3 added to the team pipeline (offline, 2x T4)

**Owner:** Member 1. Built by `models/fingerprint_mlp/notebooks/build_m1_notebook.py --variant m3`.

**Base pipeline (credited):** Member 7's v10 notebook (LB 0.343): COCONUT + PubChemLite candidate pool, Member 3's
ResidualMLP, Member 7's contrastive peak transformer, line-up reranker and synthetic-library penalty.

**Architecture 3** (`common/m1_models.py`, cells in `notebooks/m3_cells.py`) is the consensus of a three-expert
debate (`models/fingerprint_mlp/docs/`). Arch 2 v1 scored 0.408 on the NP-proxy slice against 0.63-0.65 for every
model without its instrument flag; in training, timsTOF spectra are almost all enveda-180 synthetic chemistry, and
every test spectrum is timsTOF. Arch 3 is Arch 2's conditioned contrastive MLP **without the instrument flag**, with
isomer-first window negatives that never include held-out validation structures, timsTOF-like augmentation,
collision-energy dropout and a 0.5 fingerprint loss. Two arms train in parallel: the core and the core + a
training-only provenance bias. Checkpoints, the fingerprint weight alpha, fusion weights and the reranker feature set
are chosen on 0.5 x balanced + 0.5 x NP-proxy(S); NP-proxy(R), a disjoint half, is only reported. Check 0 re-scores
Arch 2 v1 with the flag switched off (attach the `m1-casmi-v1` output), and five go/no-go gates decide whether the run
is worth a submission.

**Attach:** competition data, an RDKit 2026.03.3 cp313 wheel, COCONUT `coconut_csv_lite` (Nov 2026), PubChemLite
exposomics (Sep 2026), the `m1-casmi-v1` notebook output. Accelerator GPU T4 x2, internet off.
"""


HEADER_M4 = """# Member 1: CASMI on Kaggle, Architecture 4 with a penalty-first pipeline (offline, 2x T4)

**Owner:** Member 1. Built by `models/fingerprint_mlp/notebooks/build_m1_notebook.py --variant m4`.

**Base pipeline (credited):** Member 7's v10 notebook (LB 0.343), run unchanged first: COCONUT + PubChemLite candidate
pool, Member 3's ResidualMLP, Member 7's contrastive peak transformer, line-up reranker and synthetic-library penalty.
Its answer is kept as `sub_team_standard.csv`.

**Architecture 4** (`common/m1_models.py`, cells in `notebooks/m4_cells.py`) is the consensus of the second
three-expert debate (`models/fingerprint_mlp/docs/v4/`). v3 (LB 0.316) won every validation slice and lost on the
board: the submitted ranking is decided after the synthetic penalty removes tier A, and neither the model nor the
reranker was trained or selected on that decision. Arch 4 trains Arch 3's flag-free retriever with negatives from the
anchor's own penalty tier only (two arms: blocked, and blocked + test-matched timsTOF restyling), and the whole
pipeline runs penalty-first: tier A is removed before fusion, line-ups, gap features and reranker training. Choices are
made on 0.5 NP-proxy(S) + 0.5 N-lib(S) as submitted; gates G0-G4 pick one of `sub_m1_pf.csv`, `sub_team_pf.csv`
and `sub_team_standard.csv` as `submission.csv`.

**Attach:** competition data, an RDKit 2026.03.3 cp313 wheel, COCONUT `coconut_csv_lite` (Nov 2026), PubChemLite
exposomics (Sep 2026), the `m1-casmi-v3` notebook output (v3's checkpoint, the control). GPU T4 x2, internet off.
"""


def load_cells(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(base_path, out_path, smoke=False, env=None, variant="v1"):
    if variant == "m4":
        c3 = load_cells("m4_cells")
        header_txt, config, smoke_env = HEADER_M4, c3.CONFIG, c3.SMOKE_ENV
        train_cell, score_cell = c3.TRAIN_CELL, c3.SCORE_CELL
    elif variant == "m3":
        c3 = load_cells("m3_cells")
        header_txt, config, smoke_env = HEADER_M3, c3.CONFIG, c3.SMOKE_ENV
        train_cell, score_cell, r_vec, r_feats, r_sets = (c3.TRAIN_CELL, c3.SCORE_CELL, c3.RERANK_VEC,
                                                          c3.RERANK_FEATS, c3.RERANK_SETS)
    else:
        header_txt, config, smoke_env = HEADER, CONFIG, SMOKE_ENV
        train_cell, score_cell, r_vec, r_feats, r_sets = TRAIN_CELL, SCORE_CELL, RERANK_VEC, RERANK_FEATS, RERANK_SETS
    nb = json.loads(Path(base_path).read_text(encoding="utf-8"))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]

    def find(prefix):
        hits = [i for i, s in enumerate(src) if s.lstrip().startswith(prefix)]
        if len(hits) != 1:
            raise SystemExit(f"expected one cell starting with {prefix!r}, found {hits}")
        return hits[0]

    i_full = find("%%writefile m7/common/full.py")
    i_contr = find("%%writefile m7/common/contrastive.py")
    i_cfg = find("# ---- Config")
    i_stage_a = find("# ---- Stage A")
    i_arch3 = find("# ---- Architecture 3")
    i_rerank = find("# ---- Stage 2: line-up reranker")
    i_submit = find("# ---- submission.csv")

    src[i_full] = replace_once(src[i_full], "best, best_state = vl, {", "best, best_state = crit, {", "full.py fix")
    src[i_cfg] = src[i_cfg] + "\n" + config
    r = src[i_rerank]
    if variant == "m4":  # the team reranker runs unchanged (standard); Arch 4 enters in the penalty-first cell
        r_vec = r_feats = r_sets = ""
    r = replace_once(r, "    # library score of every candidate", r_vec + "    # library score of every candidate",
                     "reranker vectors")
    r = replace_once(r, '            t.insert(0, "cand", cand)', r_feats + '            t.insert(0, "cand", cand)',
                     "reranker features")
    r = replace_once(r, "    ablation, oofs = [], {}", r_sets + "    ablation, oofs = [], {}", "reranker sets")
    if variant == "m3":
        r = replace_once(r, c3.RERANK_BEST_OLD, c3.RERANK_BEST_NEW, "reranker set choice")
    r = replace_once(r, '"contrastive_features": CLIP is not None,',
                     '"contrastive_features": CLIP is not None, "member1_features": bool(M1_FEATS),', "rerank info")
    src[i_rerank] = r
    src[i_submit] = replace_once(src[i_submit], '"synthetic_penalty": SYN_INFO,',
                                 '"synthetic_penalty": SYN_INFO, "member1": M1_INFO,', "summary")
    new = [dict(c, source=s.splitlines(keepends=True)) for c, s in zip(cells, src, strict=True)]
    module = "%%writefile m7/common/m1_models.py\n" + MODULE.read_text(encoding="utf-8")
    header = {"cell_type": "markdown", "metadata": {}, "source": header_txt.splitlines(keepends=True)}
    # insert from the back so earlier indices stay valid
    if variant == "m3":
        new.insert(i_submit + 1, code(c3.FINAL_CELL))
    elif variant == "m4":
        new.insert(i_submit + 1, code(c3.PF_CELL))
    new.insert(i_arch3 + 1, code(score_cell))
    new.insert(i_stage_a + 1, code(train_cell))
    new.insert(i_contr + 1, code(module))
    if smoke:
        new.insert(i_cfg, code(smoke_env))
    if env:
        new.insert(i_cfg, code(env_cell(env)))
    new[0] = header
    for k, c in enumerate(new):
        c["id"] = f"m1-{k:02d}"
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"] = new
    Path(out_path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(new)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="Member 7's pooling_kaggle_v10.ipynb")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", choices=["v1", "m3", "m4"], default="v1",
                    help="v1: Architectures 1 + 2; m3: Architecture 3 (first debate); m4: Architecture 4 (second "
                         "debate, penalty-first)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="bake a setting into the notebook, e.g. --env M1_A2_SEEDS=0,1 (repeatable)")
    a = ap.parse_args(argv)
    env = dict(kv.split("=", 1) for kv in a.env)
    n = build(a.base, a.out, a.smoke, env, a.variant)
    print(f"wrote {a.out} ({n} cells{', smoke test' if a.smoke else ''})")


if __name__ == "__main__":
    main()
