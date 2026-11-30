"""Notebook cells for Member 1's Architecture 3, used by ``build_m1_notebook.py --variant m3``. Owner: Member 1.

Architecture 3 is the consensus of a three-expert debate (``models/fingerprint_mlp/docs/``): Arch 2's conditioned
contrastive MLP without the instrument flag, with isomer-first window negatives that never include held-out
validation structures, timsTOF-like augmentation, collision-energy dropout and a 0.5 fingerprint loss. Two arms
train in parallel, one per GPU: the core, and the core plus a training-only provenance bias. Everything is selected
on 0.5 x balanced + 0.5 x NP-proxy(S) and reported on NP-proxy(R), a disjoint half. Check 0 re-scores Arch 2 v1 with
its instrument flag switched off, and the go/no-go gates decide whether the run is worth a submission.
"""

CONFIG = """
# ---- Member 1: Architecture 3 (flag-free debiased retriever; env vars override) ----
M1_ON = E("M1", "1") == "1"
M3_KW = {"n_bins": int(E("M3_BINS", 1200)), "nl_bins": int(E("M3_NL_BINS", 600)), "width": int(E("M3_WIDTH", 1536)),
         "depth": int(E("M3_DEPTH", 4)), "dropout": 0.15, "emb": 256}
M3_EPOCHS = int(E("M3_EPOCHS", 24))
M3_MAX_MIN = float(E("M3_MAX_MIN", 40))  # per seed
M3_SEEDS = [int(x) for x in E("M3_SEEDS", "0,1").split(",")]
M3_NEG, M3_ISO = int(E("M3_NEG", 63)), int(E("M3_ISO", 24))
M3_E180_KEEP = float(E("M3_E180_KEEP", 0.5))
M3_AUG = {"drop": 0.15, "ppm": 5.0, "log_sigma": 0.2}
M3_CE_DROP = 0.15
M3_BCE = 0.5
M3_ALPHA = [0.0, 0.25, 0.5, 1.0]  # weight of the fingerprint-head log-likelihood next to the cosine
M1_FUSE = [0.0, 0.5, 1.0, 1.5]  # weight grid for each Member 1 model in the fused first stage
print("member 1 / arch 3:", M1_ON, M3_KW, M3_EPOCHS, "epochs, seeds", M3_SEEDS, "| negatives", M3_NEG, "isomers",
      M3_ISO, "| e180 keep", M3_E180_KEEP)
"""

SMOKE_ENV = """# ---- SMOKE TEST settings (built with --smoke): small and fast, not for submission ----
os.environ.update({"POOL_N_VAL": "300", "POOL_PER_STRUCTURE": "2", "POOL_ENC_EPOCHS": "1", "POOL_ENC_MAX_MIN": "8",
                   "POOL_POOL_EPOCHS": "1", "POOL_CLIP_EPOCHS": "1", "POOL_CLIP_MAX_MIN": "5",
                   "M3_EPOCHS": "1", "M3_MAX_MIN": "4"})
"""

TRAIN_CELL = r'''# ---- Member 1: train Architecture 3, two arms in parallel (core | core + provenance bias) ----
import traceback
import zlib

from common import m1_models as m1

M1, M1_INFO, M1_FEATS, M1_USE = None, {}, [], []
pool_keys_m1 = pool.key.to_numpy()
# NP-proxy halves by a fixed hash: S selects (checkpoints, alpha, fusion, reranker set), R only reports
_is_np = (truth.query_lib.astype(str) == "enveda-np-examples").to_numpy()
_half = np.array([zlib.crc32(str(m).encode()) % 2 for m in truth.molecule_id])
NP_S = set(truth.molecule_id[_is_np & (_half == 0)])
NP_R = set(truth.molecule_id[_is_np & (_half == 1)])


def m3_metrics(lists, ci=False):
    """balanced MRR@25 (all validation), NP-proxy MRR@25 (all, S, R) and composite = 0.5 balanced + 0.5 NP(S)."""
    bal = float(cp.evaluate(lists, truth, pool_keys_m1).loc["balanced", "MRR@25"])
    rr_ = cp.rank_table(lists, truth, pool_keys_m1).set_index("molecule_id").rr
    out = {"balanced": round(bal, 4), "np": round(float(rr_[list(NP_S | NP_R)].mean()), 4),
           "np_S": round(float(rr_[list(NP_S)].mean()), 4), "np_R": round(float(rr_[list(NP_R)].mean()), 4)}
    out["composite"] = round(0.5 * out["balanced"] + 0.5 * out["np_S"], 4)
    if ci:
        draws = np.random.default_rng(5).choice(rr_[list(NP_R)].to_numpy(), size=(2000, len(NP_R))).mean(1)
        out["np_R_ci"] = [round(float(np.quantile(draws, 0.025)), 4), round(float(np.quantile(draws, 0.975)), 4)]
    return out


try:
    if not M1_ON:
        raise RuntimeError("off (M1=0)")
    pool_mass_m1 = pool.mass.to_numpy()

    def raw_conditions(path, frame):
        """Collision energy, instrument and mode (not in casmi_pipeline's metadata: read from the parquet)."""
        cols = m1.read_row_columns(path, frame.row_id.to_numpy(), ["collision_energy_ev", "instrument_type"])
        ce = pd.to_numeric(pd.Series(cols["collision_energy_ev"]), errors="coerce").to_numpy()
        inst = pd.Series(cols["instrument_type"]).fillna("").astype(str).to_numpy()
        return ce, inst, frame.ionization_mode.astype(str).to_numpy()

    RAW = {"tr": raw_conditions(TRAIN_PATH, train_rows), "va": raw_conditions(TRAIN_PATH, queries),
           "te": raw_conditions(test_path, test)}
    COND3 = {s: m1.condition_matrix_flagfree(r[0], r[2]) for s, r in RAW.items()}
    TIMS = {s: (np.char.lower(r[1].astype(str)) == "timstof").astype(np.float32) for s, r in RAW.items()}
    M1_INFO["collision_energy_known"] = {s: round(float(np.isfinite(r[0]).mean()), 3) for s, r in RAW.items()}
    M1_INFO["timsTOF_share"] = {s: round(float(v.mean()), 3) for s, v in TIMS.items()}
    M1_INFO["np_halves"] = {"S": len(NP_S), "R": len(NP_R)}
    print("member 1 conditions:", M1_INFO)
    va_prec, va_add = queries.precursor_mz.to_numpy(np.float32), cp.adduct_ids(queries.adduct.astype(str))
    te_prec, te_add = test.precursor_mz.to_numpy(np.float32), cp.adduct_ids(test.adduct.astype(str))
    pos_va = queries.assign(pos=np.arange(len(queries))).groupby("molecule_id").pos.apply(np.array)
    m1_val_sets = [pos_va[m] for m in truth.molecule_id]
    m1_val_mass = queries.groupby("molecule_id").neutral_mass.apply(consensus_mass).reindex(truth.molecule_id)
    # checkpoint subset: the first 600 validation molecules plus every NP-proxy(S) molecule
    ck = np.flatnonzero((np.arange(len(truth)) < 600) | truth.molecule_id.isin(NP_S).to_numpy())
    ck_first = truth.iloc[[i for i in ck if i < 600]]
    ck_np = list(truth.molecule_id.iloc[ck][truth.molecule_id.iloc[ck].isin(NP_S)])

    # never sample a held-out validation structure as a negative; provenance of every pool row for the bias arm
    BANNED = pool.key.isin(set(truth.true_key)).to_numpy()
    PROV = np.full(len(pool), 3, dtype=np.int64)  # 3 external
    PROV[pool.key.isin(set(meta.inchikey14)).to_numpy()] = 2  # other training structure (natural)
    PROV[SYN_B] = 1
    PROV[SYN_A] = 0
    M1_INFO["banned_negatives"] = int(BANNED.sum())

    m3_spec = {k: data[k] for k in ("mz", "intensity", "precursor", "adduct")} | {"cond": COND3["tr"]}
    m3_grp = group_indices(train_rows.inchikey14.to_numpy().astype(str))
    keys_ = sorted(m3_grp)
    m3_keep = np.array([M3_E180_KEEP if k in TIER_A_KEYS else 1.0 for k in keys_])
    runs, errors = {"m3_core": {}, "m3_bias": {}}, {}

    def make_score(device):
        def score(model):  # checkpoint criterion: composite on the checkpoint subset, plain cosine
            H = m1.spectrum_vectors(model, va_mz, va_in, va_prec, va_add, COND3["va"], device)
            q = m1.query_vectors(model, [m1_val_sets[i] for i in ck], H, device)
            masses = m1_val_mass.iloc[ck]
            sims = m1.window_cosine(model, pool_fp, pool_mass_m1, masses, q, device, PPM)
            rank = rank_from_similarity(cp, pool, sims, masses)
            bal = float(cp.evaluate(rank, ck_first, pool_keys_m1).loc["balanced", "MRR@25"])
            rr_ = cp.rank_table(rank, truth.iloc[ck], pool_keys_m1).set_index("molecule_id").rr
            return 0.5 * bal + 0.5 * float(rr_[ck_np].mean()) if ck_np else bal
        return score

    def train_arm(name, device, train_data_spec):
        for seed in M3_SEEDS:
            try:
                torch.manual_seed(seed)
                model = m1.ConditionedRetriever(**M3_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS, n_cond=3)
                bias = m1.ProvenanceBias() if name == "m3_bias" else None
                model, hist = m1.train_retriever(
                    model, train_data_spec, m3_grp, keys_, key_index, pool_fp, pool_mass_m1, device, epochs=M3_EPOCHS,
                    batch=256, n_neg=M3_NEG, lr=5e-4, ppm=PPM, aux_weight=M3_BCE, max_minutes=M3_MAX_MIN, seed=seed,
                    keep_prob=m3_keep, score_fn=make_score(device), n_iso=M3_ISO, banned=BANNED, augment=M3_AUG,
                    ce_drop=M3_CE_DROP, bias=bias, q_tims=TIMS["tr"], prov=PROV,
                    log=lambda r, s=seed: print(f"{name} seed {s}:", r, flush=True))
                table = bias.table.detach().cpu().numpy().round(3).tolist() if bias is not None else None
                runs[name][seed] = (model, hist.assign(seed=seed), table)
            except Exception as e:
                traceback.print_exc()
                errors[f"{name}_seed{seed}"] = repr(e)[:300]

    n_m3 = sum(p.numel() for p in m1.ConditionedRetriever(**M3_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS,
                                                          n_cond=3).parameters())
    stamp(f"member 1: arch 3 {n_m3 / 1e6:.1f}M parameters x seeds {M3_SEEDS} x 2 arms, {len(train_rows):,} training "
          f"spectra, {int(BANNED.sum()):,} validation structures banned as negatives")
    if len(DEVS) >= 2:  # GPU 0: core arm, GPU 1: bias arm
        threads = [threading.Thread(target=train_arm, args=("m3_core", DEVS[0], m3_spec)),
                   threading.Thread(target=train_arm, args=("m3_bias", DEVS[1], m3_spec))]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        train_arm("m3_core", DEV, m3_spec)
        train_arm("m3_bias", DEV, m3_spec)
    results = {}
    os.makedirs(f"{OUT}/m1_artifact", exist_ok=True)
    for name, by_seed in runs.items():
        if not by_seed:
            continue
        seeds_ok = sorted(by_seed)
        d = next(by_seed[seeds_ok[0]][0].parameters()).device
        members = [by_seed[s][0].to(d).eval() for s in seeds_ok]
        model = members[0] if len(members) == 1 else m1.RetrieverEnsemble(members).to(d).eval()
        hist = pd.concat([by_seed[s][1] for s in seeds_ok], ignore_index=True)
        hist.to_csv(f"{OUT}/m7_results/m1_{name}_history.csv", index=False)
        results[name] = {"model": model, "hist": hist,
                         "Hv": m1.spectrum_vectors(model, va_mz, va_in, va_prec, va_add, COND3["va"], d),
                         "Ht": m1.spectrum_vectors(model, te_mz, te_in, te_prec, te_add, COND3["te"], d)}
        M1_INFO[name] = {"seeds": seeds_ok, "per_seed_best_ckpt": {str(s): round(float(by_seed[s][1].val_mrr.max()), 4)
                                                                   for s in seeds_ok},
                         "epochs": {str(s): int(len(by_seed[s][1])) for s in seeds_ok},
                         "minutes": {str(s): float(by_seed[s][1].minutes.max()) for s in seeds_ok},
                         "bias_table": {str(s): by_seed[s][2] for s in seeds_ok if by_seed[s][2] is not None}}
        torch.save({"kwargs": {**M3_KW, "n_adducts": cp.N_ADDUCTS, "fp_bits": cp.FP_BITS, "n_cond": 3},
                    "seeds": seeds_ok,
                    "states": [{k: v.cpu() for k, v in by_seed[s][0].state_dict().items()} for s in seeds_ok]},
                   f"{OUT}/m1_artifact/arch3_{name}.pt")
    if not results:
        raise RuntimeError(f"both arms failed: {errors}")
    M1 = results
    M1_INFO.update({"params_M": round(n_m3 / 1e6, 2), "errors": errors})
    print("member 1 training:", M1_INFO)
    stamp("member 1 training done")
except Exception as exc:  # Member 1's models must not cost the run
    traceback.print_exc()
    M1, M1_INFO = None, {"error": repr(exc)[:300]}
    print("MEMBER 1 MODELS SKIPPED:", M1_INFO["error"])
'''

SCORE_CELL = r'''# ---- Member 1: check 0 (Arch 2 v1 re-scored), Arch 3 first stages, fusion, go/no-go gates ----
import glob
import itertools


def demote_syn(lists, k=25):
    """The pipeline's synthetic-library penalty (tier A to the end of the top 25, tier B after the rest)."""
    def tier(i):
        return 0 if i >= len(SYN_A) else 2 if SYN_A[i] else 1 if SYN_B[i] else 0
    out = {}
    for mol, lst in lists.items():
        top, rest = list(lst[:k]), list(lst[k:])
        head = top[:1] if top and tier(top[0]) < 2 else []
        out[mol] = head + sorted(top[len(head):], key=tier) + rest
    return out


def tier_a_top1(lists, masses):
    """Share of test top-1 that is tier A, and the tier-A share of the windows (base rate)."""
    top = np.mean([bool(SYN_A[lists[m][0]]) if len(lists[m]) and lists[m][0] < len(SYN_A) else False
                   for m in masses.index])
    lo, hi = m1.window_bounds(pool_mass_arr, masses.to_numpy(), PPM)
    base = np.mean([SYN_A[a:b].mean() if b > a else 0.0 for a, b in zip(lo, hi, strict=True)])
    return round(float(top), 4), round(float(base), 4)


GATES = {}
try:
    if M1 is None:
        raise RuntimeError("member 1 models not trained")
    OUTS = {}  # name -> {"val"/"test": {"q", "fp", "cos", "ll"}}

    def windows_of(model, Hs, d):
        out = {}
        for split, sets_, H, masses in (("val", val_sets, Hs[0], val_mass), ("test", test_sets, Hs[1], test_mass)):
            q, fp = m1.query_vectors(model, sets_, H, d, with_fp=True)
            out[split] = {"q": q, "fp": fp, "cos": m1.window_cosine(model, pool_fp, pool_mass_arr, masses, q, d, PPM),
                          "ll": m1.window_loglik(pool_fp, pool_mass_arr, masses, fp, PPM)}
        return out

    for name, r in M1.items():
        OUTS[name] = windows_of(r["model"], (r["Hv"], r["Ht"]), next(r["model"].parameters()).device)

    # check 0: Arch 2 v1 as trained, with its instrument flag off, with CE hidden, and its spectrum-free prior
    CHECK0 = {}
    v1_paths = glob.glob("/kaggle/input/**/m1_artifact/arch2_conditioned_retriever.pt", recursive=True)
    V1 = None
    if v1_paths:
        ck_ = torch.load(v1_paths[0], map_location="cpu", weights_only=False)
        if "state" in ck_:
            d0 = DEVS[0]
            V1 = m1.ConditionedRetriever(**ck_["kwargs"]).to(d0).eval()
            V1.load_state_dict(ck_["state"])
            c_va, c_te = (m1.condition_matrix(*RAW[s]) for s in ("va", "te"))
            variants = {"v1_as_trained": (c_va, c_te), "v1_flag_off": (c_va.copy(), c_te.copy()),
                        "v1_ce_hidden": (c_va.copy(), c_te.copy())}
            for cv in variants["v1_flag_off"]:
                cv[:, 2] = 0.0
            for cv in variants["v1_ce_hidden"]:
                cv[:, 0], cv[:, 1] = 0.0, 1.0
            for vname, (cv_, ct_) in variants.items():
                Hs = (m1.spectrum_vectors(V1, va_mz, va_in, va_prec, va_add, cv_, d0),
                      m1.spectrum_vectors(V1, te_mz, te_in, te_prec, te_add, ct_, d0))
                OUTS[vname] = windows_of(V1, Hs, d0)
            qm = OUTS["v1_as_trained"]["val"]["q"].mean(0)
            qm = np.tile(qm / (np.linalg.norm(qm) + 1e-9), (len(val_sets), 1)).astype(np.float32)
            SIMS[("v1_prior", "val")] = m1.window_cosine(V1, pool_fp, pool_mass_arr, val_mass, qm, d0, PPM)
            CHECK0["v1_prior"] = m3_metrics(ranking("v1_prior", "val", BETA, W_EXPL, USE_PC))
    else:
        print("check 0 skipped: the m1-casmi-v1 output (Arch 2 v1 checkpoint) is not attached")

    # every candidate model: alpha (fingerprint log-likelihood weight) chosen on the composite
    ALPHA, STAND = {}, {}
    for name, o in OUTS.items():
        best_a = None
        for a in M3_ALPHA:
            for split in ("val", "test"):
                SIMS[(name, split)] = m1.zfuse([o[split]["cos"], o[split]["ll"]], [1.0, a])
            met = m3_metrics(ranking(name, "val", BETA, W_EXPL, USE_PC))
            if best_a is None or met["composite"] > best_a[1]["composite"]:
                best_a = (a, met)
        ALPHA[name] = best_a[0]
        for split in ("val", "test"):
            SIMS[(name, split)] = m1.zfuse([o[split]["cos"], o[split]["ll"]], [1.0, best_a[0]])
        STAND[name] = m3_metrics(ranking(name, "val", BETA, W_EXPL, USE_PC), ci=True)
        if name.startswith("v1_"):
            CHECK0[name] = STAND[name]
    print("check 0 (Arch 2 v1 re-scored):", CHECK0)
    print("standalone first stages (alpha):", {n: (ALPHA[n], STAND[n]) for n in STAND})

    arms = [n for n in ("m3_core", "m3_bias") if n in OUTS]
    best_arm = max(arms, key=lambda n: STAND[n]["composite"])
    diag = {}
    if "v1_flag_off" in STAND:
        gain = STAND["v1_flag_off"]["np"] - STAND["v1_as_trained"]["np"]
        diag = {"np_gain_flag_off": round(gain, 4),
                "confirmed": bool(gain >= 0.05 and STAND["v1_flag_off"]["np_R"] >= 0.52)}
    confirmed = diag.get("confirmed", True)
    baseline = "v1_as_trained" if "v1_as_trained" in STAND else None
    use = list(arms)
    # free fix as the baseline (round-3 amendment B1): flipped v1 at NP(R) >= 0.55 must be beaten by 0.02
    if "v1_flag_off" in STAND and STAND["v1_flag_off"]["np_R"] >= 0.55:
        baseline = "v1_flag_off"
        if STAND[best_arm]["composite"] < STAND["v1_flag_off"]["composite"] + 0.02:
            use = ["v1_flag_off"]
    # unconfirmed diagnosis and arms within noise -> prefer the bias arm (amendment C2)
    if not confirmed and len(arms) == 2 and abs(STAND[arms[0]]["composite"] - STAND[arms[1]]["composite"]) < 0.01:
        use = ["m3_bias"] if use == arms else use
    M1_USE = use

    # fusion with the team's first stage, on the composite
    base_fs = "fused" if ("fused", "val") in SIMS else tune_on
    for split in ("val", "test"):
        ranking(tune_on, split, 0.0, 0.0, True)
    team_val = {split: SIMS[(base_fs, split)] for split in ("val", "test")}

    def fused_windows(split, ws):
        return m1.zfuse([team_val[split]] + [SIMS[(n, split)] for n in M1_USE], [1.0] + list(ws))

    fuse_grid = {}
    for ws in itertools.product(M1_FUSE, repeat=len(M1_USE)):
        SIMS[("m1_try", "val")] = fused_windows("val", ws)
        fuse_grid[ws] = m3_metrics(ranking("m1_try", "val", BETA, W_EXPL, USE_PC))
        del SIMS[("m1_try", "val")]
    W_BEST = max(fuse_grid, key=lambda w: fuse_grid[w]["composite"])
    team_metrics = fuse_grid[tuple([0.0] * len(M1_USE))]
    for split in ("val", "test"):
        SIMS[("fused", split)] = fused_windows(split, W_BEST)
    val_rank["fused"] = ranking("fused", "val", BETA, W_EXPL, USE_PC)
    test_rank["fused"] = ranking("fused", "test", BETA, W_EXPL, USE_PC, k=TEST_K)
    for n in OUTS:
        val_rank[n] = ranking(n, "val", BETA, W_EXPL, USE_PC)
        test_rank[n] = ranking(n, "test", BETA, W_EXPL, USE_PC, k=TEST_K)
    for n in M1_USE:
        M1_FEATS += m1.feature_names(f"{n}_sim") + m1.feature_names(f"{n}_ll")

    # go/no-go gates 1, 2, 4 (gate 3 is the reranker rule, gate 5 the final cell), judged on the model actually used:
    # an Arch 3 arm against the baseline, or (amendment B1) the flag-off Arch 2 v1 against v1 as trained
    cand = M1_USE[0] if M1_USE == ["v1_flag_off"] else best_arm
    ref = "v1_as_trained" if cand == "v1_flag_off" else (baseline or best_arm)
    has_ref = ref in STAND and ref != cand
    lo_ci = STAND[cand]["np_R_ci"][0]
    GATES["1_np_R"] = {"model": cand, "value": STAND[cand]["np_R"], "ci": STAND[cand]["np_R_ci"],
                       "baseline": STAND[ref]["np_R"] if has_ref else None,
                       "pass": bool(STAND[cand]["np_R"] >= 0.55 and (not has_ref or lo_ci > STAND[ref]["np_R"]))}
    syn = {n: m3_metrics(demote_syn(val_rank[n])) for n in {cand, ref}}
    need = ["np_S", "np_R"] if not confirmed else ["np"]
    GATES["2_np_with_penalty"] = {"model": cand, "arm": syn[cand], "baseline": syn[ref] if has_ref else None,
                                  "keys": need, "pass": bool(not has_ref or all(syn[cand][k] - syn[ref][k] >= 0.03
                                                                                for k in need))}
    t_arm, b_arm = tier_a_top1(test_rank[cand], test_mass)
    g4 = {"arm": t_arm, "base_rate": b_arm}
    if "v1_as_trained" in OUTS:
        t_v1, _ = tier_a_top1(test_rank["v1_as_trained"], test_mass)
        g4.update({"v1": t_v1, "pass": bool(t_arm <= 0.8 * t_v1 and (t_arm - b_arm) <= 0.5 * (t_v1 - b_arm))})
    GATES["4_tier_A_top1"] = g4
    M1_INFO.update({"check0": CHECK0, "diagnosis": diag, "alpha": ALPHA, "standalone": STAND, "best_arm": best_arm,
                    "baseline": baseline, "use": M1_USE, "fuse_base": base_fs, "fuse_weights": list(W_BEST),
                    "fused": fuse_grid[W_BEST], "team_first_stage": team_metrics,
                    "fuse_grid": {",".join(map(str, k)): v["composite"] for k, v in fuse_grid.items()},
                    "first_stage_val_MRR": {n: STAND[n]["balanced"] for n in STAND} | {
                        "fused": fuse_grid[W_BEST]["balanced"], "team": team_metrics["balanced"]},
                    "gates": GATES})
    print(f"member 1 uses {M1_USE} (best arm {best_arm}, baseline {baseline}); fusion weights {W_BEST}: "
          f"{fuse_grid[W_BEST]} vs team {team_metrics}")
    print("gates so far:", GATES)
    stamp("member 1 scoring done")
except Exception as exc:
    traceback.print_exc()
    M1, M1_FEATS, M1_USE = None, [], []
    M1_INFO["score_error"] = repr(exc)[:300]
    print("MEMBER 1 SCORING SKIPPED:", M1_INFO["score_error"])
'''

RERANK_VEC = '''    M1VEC = {}
    if M1 is not None and M1_FEATS:  # Member 1 vectors of every line-up candidate
        all_m1 = np.concatenate([np.asarray(c) for c in list(cand_val.values()) + list(cand_test.values())])
        for nm in M1_USE:
            mdl = M1[nm]["model"] if nm in M1 else V1
            M1VEC[nm] = m1.molecule_vectors(mdl, pool_fp, all_m1, next(mdl.parameters()).device)

'''

RERANK_FEATS = '''            if M1 is not None and M1_FEATS:  # Member 1's scores, relative to line-up and isomers
                parts = [t.reset_index(drop=True)]
                for nm in M1_USE:
                    o, (U1, V1M) = OUTS[nm][split], M1VEC[nm]
                    parts.append(m1.lineup_features(f"{nm}_sim", V1M[np.searchsorted(U1, cand)] @ o["q"][i],
                                                    pool_formula[cand]))
                    ll3 = m1.bernoulli_loglik(o["fp"][i], np.unpackbits(pool_fp[cand], axis=1))
                    parts.append(m1.lineup_features(f"{nm}_ll", ll3, pool_formula[cand]))
                t = pd.concat(parts, axis=1)
'''

RERANK_SETS = '''    if M1 is not None and M1_FEATS:
        sets["+ member 1 MLPs"] = rr.ALL_FEATURES + (rr.CLIP_FEATURES if CLIP is not None else []) + M1_FEATS
'''

# replaces the team's "best feature set by balanced MRR" line (gate 3: Member 1 features never cost NP-proxy)
RERANK_BEST_OLD = "    BEST_SET = max(eligible, key=lambda n: abl.balanced_MRR[n])\n"
RERANK_BEST_NEW = '''    SEL = {n: m3_metrics(lists_from(TAB_VAL, oofs[n])) for n in eligible}
    BEST_SET = max(eligible, key=lambda n: SEL[n]["composite"])  # Member 1 consensus: 0.5 balanced + 0.5 NP(S)
    _others = [n for n in eligible if n != "+ member 1 MLPs"]
    if BEST_SET == "+ member 1 MLPs" and _others:
        _ref = max(_others, key=lambda n: SEL[n]["composite"])
        if SEL[BEST_SET]["np"] < SEL[_ref]["np"] or SEL[BEST_SET]["balanced"] < SEL[_ref]["balanced"] - 0.003:
            print(f"member 1 reranker features dropped (gate 3): {SEL[BEST_SET]} vs {_ref} {SEL[_ref]}")
            BEST_SET = _ref
    GATES["3_reranker"] = {"sets": SEL, "chosen": BEST_SET, "pass": BEST_SET == "+ member 1 MLPs"}
    M1_INFO["gates"] = GATES
'''

FINAL_CELL = r'''# ---- Member 1: gate 5 (changed top-1 vs the m1 v1 submission) and the go/no-go verdict ----
try:
    v1_sub = glob.glob("/kaggle/input/**/m1-casmi-v1/**/submission.csv", recursive=True) or [
        p for p in glob.glob("/kaggle/input/**/submission.csv", recursive=True) if "m1-casmi-v1" in p]
    new_sub = pd.read_csv(f"{OUT}/submission.csv")
    if v1_sub:
        old = pd.read_csv(v1_sub[0]).set_index("molecule_id").smiles.str.split(";").str[0]
        new = new_sub.set_index("molecule_id").smiles.str.split(";").str[0]
        changed = int((old.reindex(new.index) != new).sum())
        GATES["5_changed_top1"] = {"changed": changed, "pass": changed >= 8}
    else:
        GATES["5_changed_top1"] = {"changed": None, "pass": None, "note": "m1 v1 submission not attached"}
    verdict = all(g.get("pass") is not False for g in GATES.values()) and bool(GATES)
    M1_INFO["gates"], M1_INFO["go"] = GATES, verdict
    with open(f"{OUT}/m7_results/summary.json") as f:
        s_ = json.load(f)
    s_["member1"] = M1_INFO
    with open(f"{OUT}/m7_results/summary.json", "w") as f:
        json.dump(s_, f, indent=2, default=str)
    print("member 1 gates:", json.dumps(GATES, default=str))
    print("MEMBER 1 GO" if verdict else "MEMBER 1 NO-GO (see gates)")
except Exception as exc:
    traceback.print_exc()
    print("member 1 final check failed:", repr(exc)[:300])
'''
