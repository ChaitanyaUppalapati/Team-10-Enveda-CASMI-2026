"""Notebook cells for Member 1's Architecture 4, used by ``build_m1_notebook.py --variant m4``. Owner: Member 1.

Architecture 4 is the consensus of the second three-expert debate (``models/fingerprint_mlp/docs/v4/``). v3 lost on
the board although it won every validation slice: the submitted ranking is decided after the synthetic penalty
removes tier A, and neither v3 nor the reranker was trained or selected on that decision. Arch 4 keeps Arch 3's
flag-free retriever and adds:

- stratum-blocked InfoNCE (window and in-batch negatives only from the anchor's own penalty tier: A, B or natural);
- BCE 0.3 and 32 epochs x 3 seeds per arm; GPU 1 adds test-matched timsTOF restyling of natural spectra;
- a penalty-first pipeline: tier A removed before fusion, line-ups, gap features and reranker training, for the
  team-only baseline and with Member 1 alike;
- selection on composite4 = 0.5 NP-proxy(S) + 0.5 N-lib(S) as submitted, one-SE rule toward least Member 1 influence;
- gates G0-G4 and three submission files, one of which becomes submission.csv.

Member 7's v10 pipeline runs unchanged first, so ``sub_team_standard.csv`` is v10's own answer.
"""

CONFIG = """
# ---- Member 1: Architecture 4 (stratum-blocked retriever, penalty-first; env vars override) ----
M1_ON = E("M1", "1") == "1"
M4_KW = {"n_bins": int(E("M4_BINS", 1200)), "nl_bins": int(E("M4_NL_BINS", 600)), "width": int(E("M4_WIDTH", 1536)),
         "depth": int(E("M4_DEPTH", 4)), "dropout": 0.15, "emb": 256}
M4_EPOCHS = int(E("M4_EPOCHS", 32))
M4_MAX_MIN = float(E("M4_MAX_MIN", 35))  # per seed
M4_SEEDS = [int(x) for x in E("M4_SEEDS", "0,1,2").split(",")]
M4_NEG, M4_ISO = int(E("M4_NEG", 63)), int(E("M4_ISO", 24))
M4_E180_KEEP = float(E("M4_E180_KEEP", 0.5))
M4_AUG = {"drop": 0.15, "ppm": 5.0, "log_sigma": 0.2}
M4_CE_DROP = 0.15
M4_BCE = 0.3
M4_LAMS, M4_GAMMAS = [0.0, 3.0, 6.0, 10.0], [0.8, 1.0, 1.2]  # restyling grid, fitted label-free on test statistics
M4_FUSE = [0.0, 0.5, 1.0]  # Arch 4 weight in the penalty-first first stage
M1_SUBMIT = E("M1_SUBMIT", "auto")  # auto | m1_pf | team_pf | team_standard
print("member 1 / arch 4:", M1_ON, M4_KW, M4_EPOCHS, "epochs, seeds", M4_SEEDS, "| negatives", M4_NEG, "isomers",
      M4_ISO, "| e180 keep", M4_E180_KEEP, "| submit", M1_SUBMIT)
"""

SMOKE_ENV = """# ---- SMOKE TEST settings (built with --smoke): small and fast, not for submission ----
os.environ.update({"POOL_N_VAL": "300", "POOL_PER_STRUCTURE": "2", "POOL_ENC_EPOCHS": "1", "POOL_ENC_MAX_MIN": "8",
                   "POOL_POOL_EPOCHS": "1", "POOL_CLIP_EPOCHS": "1", "POOL_CLIP_MAX_MIN": "5",
                   "M4_EPOCHS": "1", "M4_MAX_MIN": "3", "M4_SEEDS": "0"})
"""

TRAIN_CELL = r'''# ---- Member 1: train Architecture 4, two arms in parallel (blocked | blocked + timsTOF restyling) ----
import traceback
import zlib

from common import m1_models as m1

M1, M1_INFO, M1_FEATS, M1_USE = None, {}, [], []
pool_keys_m1 = pool.key.to_numpy()
# validation slices; every half split by the same fixed hash: S selects, R only reports
_half = np.array([zlib.crc32(str(m).encode()) % 2 for m in truth.molecule_id])
_is_np = (truth.query_lib.astype(str) == "enveda-np-examples").to_numpy()
_is_a = truth.true_key.isin(TIER_A_KEYS).to_numpy()
_is_nat = ~_is_a & ~truth.true_key.isin(TIER_B_KEYS).to_numpy()
_ids = truth.molecule_id.to_numpy()
NP_S, NP_R = set(_ids[_is_np & (_half == 0)]), set(_ids[_is_np & (_half == 1)])
NLIB_S, NLIB_R = set(_ids[_is_nat & ~_is_np & (_half == 0)]), set(_ids[_is_nat & ~_is_np & (_half == 1)])
NONA = set(_ids[~_is_a])  # slice (b): every answer that is not tier A (the reranker's penalty-first training set)
NONA_S = set(_ids[~_is_a & (_half == 0)])
FOLD_NLIB = len(NLIB_S) + len(NLIB_R) < 150  # too few natural library answers: their weight moves to slice (b)
M1_INFO["slices"] = {"np_S": len(NP_S), "np_R": len(NP_R), "nlib_S": len(NLIB_S), "nlib_R": len(NLIB_R),
                     "non_A": len(NONA), "nlib_folded": FOLD_NLIB}
print("member 1 slices:", M1_INFO["slices"])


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


def rr_of(lists, mols):
    """Reciprocal rank of the answer (top 25) for the given validation molecules, as a Series."""
    mols = [m for m in truth.molecule_id if m in mols and m in lists]
    if not mols:
        return pd.Series(dtype=float)
    t = cp.rank_table(lists, truth[truth.molecule_id.isin(mols)], pool_keys_m1)
    return t.set_index("molecule_id").rr


def m4_metrics(lists, ci=False):
    """Penalty-first slices of lists that already have tier A removed; NP / N-lib scored as submitted (tier B
    demoted), slice (b) without the tier-B demotion. composite4 = 0.5 NP(S) + 0.5 N-lib(S)."""
    dem = demote_syn(lists)
    r = rr_of(dem, NP_S | NP_R | NLIB_S | NLIB_R)
    rb = rr_of(lists, NONA)

    def mean(s, ids):
        v = s[[m for m in s.index if m in ids]]
        return round(float(v.mean()), 4) if len(v) else float("nan")
    out = {"np": mean(r, NP_S | NP_R), "np_S": mean(r, NP_S), "np_R": mean(r, NP_R), "nlib_S": mean(r, NLIB_S),
           "nlib_R": mean(r, NLIB_R), "b": mean(rb, NONA), "b_S": mean(rb, NONA_S)}
    out["composite"] = round(composite_of(comp_rr(lists)), 4)  # the same number the selection rules use
    if ci:
        v = r[[m for m in r.index if m in NP_R]].to_numpy()
        draws = np.random.default_rng(5).choice(v, size=(2000, len(v))).mean(1) if len(v) else np.zeros(1)
        out["np_R_ci"] = [round(float(np.quantile(draws, 0.025)), 4), round(float(np.quantile(draws, 0.975)), 4)]
    return out


def comp_rr(lists):
    """Per-molecule reciprocal ranks behind composite4 (as submitted), for paired comparisons."""
    return rr_of(demote_syn(lists), NP_S | NLIB_S | NP_R | NLIB_R) if not FOLD_NLIB else pd.concat(
        [rr_of(demote_syn(lists), NP_S | NP_R), rr_of(lists, NONA - NP_S - NP_R)])


def composite_of(rr):
    sel = NONA_S - NP_S if FOLD_NLIB else NLIB_S

    def mean(ids):
        v = rr[[m for m in rr.index if m in ids]]
        return float(v.mean()) if len(v) else 0.0
    return 0.5 * mean(NP_S) + 0.5 * mean(sel)


def composite_se(rr_a, rr_b, n=1000):
    """Paired bootstrap SE of composite4(a) - composite4(b), resampling molecules within each selection slice."""
    rng = np.random.default_rng(11)
    sel = NONA_S - NP_S if FOLD_NLIB else NLIB_S
    parts = []
    for ids in (NP_S, sel):
        m = [x for x in rr_a.index if x in ids and x in rr_b.index]
        parts.append((rr_a[m] - rr_b[m]).to_numpy())
    draws = [0.5 * (rng.choice(parts[0], len(parts[0])).mean() if len(parts[0]) else 0.0)
             + 0.5 * (rng.choice(parts[1], len(parts[1])).mean() if len(parts[1]) else 0.0) for _ in range(n)]
    return float(np.std(draws))


def one_se_pick(options, rrs):
    """options ordered from least to most Member 1 influence; the first within one paired SE of the best."""
    comps = {o: composite_of(rrs[o]) for o in options}
    best = max(options, key=comps.get)
    for o in options:
        if comps[o] >= comps[best] - composite_se(rrs[best], rrs[o]):
            return o, comps
    return best, comps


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
    va_prec, va_add = queries.precursor_mz.to_numpy(np.float32), cp.adduct_ids(queries.adduct.astype(str))
    te_prec, te_add = test.precursor_mz.to_numpy(np.float32), cp.adduct_ids(test.adduct.astype(str))
    pos_va = queries.assign(pos=np.arange(len(queries))).groupby("molecule_id").pos.apply(np.array)
    m1_val_sets = [pos_va[m] for m in truth.molecule_id]
    m1_val_mass = queries.groupby("molecule_id").neutral_mass.apply(consensus_mass).reindex(truth.molecule_id)

    # strata = the penalty's tiers: 0 tier A, 1 tier B, 2 natural (other training + external)
    BANNED = pool.key.isin(set(truth.true_key)).to_numpy()
    STRATUM = np.full(len(pool), 2, dtype=np.int64)
    STRATUM[SYN_B] = 1
    STRATUM[SYN_A] = 0
    m4_grp = group_indices(train_rows.inchikey14.to_numpy().astype(str))
    keys_ = sorted(m4_grp)
    anchor_rows = np.array([key_index[k] for k in keys_], dtype=np.int64)
    n_nat = int((STRATUM[anchor_rows] == 2).sum())
    b_anchor = anchor_rows[STRATUM[anchor_rows] == 1]
    b_med = 0.0
    if len(b_anchor):
        smp = np.random.default_rng(0).choice(b_anchor, size=min(2000, len(b_anchor)), replace=False)
        lo_, hi_ = m1.window_bounds(pool_mass_m1, pool_mass_m1[smp], PPM)
        ilo_, ihi_ = m1.isomer_bounds(pool_mass_m1, smp)
        _, val_ = m1.window_negatives(np.random.default_rng(0), smp, lo_, hi_, ilo_, ihi_, M4_NEG, M4_ISO, BANNED,
                                      STRATUM)
        b_med = float(np.median(val_.sum(1)))
    NAT3 = STRATUM == 2  # natural rows by the penalty's tiers, kept for restyling whatever the strata become
    if n_nat < 20000 or b_med < 8:  # fallback: two strata, tier A vs the rest
        STRATUM = np.where(STRATUM == 0, 0, 1).astype(np.int64)
    M1_INFO["strata"] = {"natural_anchors": n_nat, "tier_B_median_valid_negatives": b_med,
                         "n_strata": int(len(np.unique(STRATUM))),
                         "anchors_per_stratum": {int(s): int((STRATUM[anchor_rows] == s).sum())
                                                 for s in np.unique(STRATUM)}}
    print("member 1 strata:", M1_INFO["strata"])

    # restyling (GPU 1): stratum-N non-timsTOF spectra, fitted label-free to the test spectra's statistics
    row_nat = NAT3[np.array([key_index[k] for k in train_rows.inchikey14.astype(str)])]
    RS_ROWS = row_nat & (TIMS["tr"] == 0)
    RS = None
    try:
        te_stats = m1.input_stats(te_mz, te_in, te_prec)
        cand_rows = np.flatnonzero(RS_ROWS)
        fit_rows = np.random.default_rng(0).choice(cand_rows, size=min(20000, len(cand_rows)), replace=False)
        f_mz, f_in = torch.as_tensor(data["mz"][fit_rows]), torch.as_tensor(data["intensity"][fit_rows])
        f_prec = torch.as_tensor(data["precursor"][fit_rows])
        f_cond = torch.as_tensor(COND3["tr"][fit_rows])
        ce_test = COND3["te"][:, 0][COND3["te"][:, 1] == 0]
        d_raw = m1.stats_distance(m1.input_stats(f_mz.numpy(), f_in.numpy(), f_prec.numpy()), te_stats)
        fit_grid = {}
        for lam in M4_LAMS:
            for gam in M4_GAMMAS:
                torch.manual_seed(0)
                r_mz, r_in, _ = m1.restyle_peaks(f_mz.clone(), f_in.clone(), f_prec, f_cond, torch.ones(len(fit_rows),
                                                 dtype=torch.bool), lam, gam, 8.0, ce_test)
                fit_grid[(lam, gam)] = m1.stats_distance(m1.input_stats(r_mz.numpy(), r_in.numpy(), f_prec.numpy()),
                                                         te_stats)
        RS_BEST = min(fit_grid, key=fit_grid.get)
        RS = {"rows": RS_ROWS, "p": 0.5, "lam": RS_BEST[0], "gamma": RS_BEST[1], "ppm": 8.0, "ce": ce_test}
        M1_INFO["restyle"] = {"rows": int(RS_ROWS.sum()), "lam": RS_BEST[0], "gamma": RS_BEST[1],
                              "distance_raw": round(d_raw, 4), "distance_best": round(fit_grid[RS_BEST], 4),
                              "halves": bool(fit_grid[RS_BEST] <= 0.5 * d_raw),
                              "grid": {f"{k[0]},{k[1]}": round(v, 4) for k, v in fit_grid.items()},
                              "test_stats": dict(zip(m1.STAT_NAMES, te_stats.mean(0).round(4).tolist(), strict=True)),
                              "train_stats": dict(zip(m1.STAT_NAMES, m1.input_stats(
                                  f_mz.numpy(), f_in.numpy(), f_prec.numpy()).mean(0).round(4).tolist(), strict=True))}
        print("member 1 restyling fit:", M1_INFO["restyle"])
        del f_mz, f_in, f_prec, f_cond
    except Exception as e:  # a failed fit must not cost the run: GPU 1 is then skipped
        traceback.print_exc()
        RS, M1_INFO["restyle"] = None, {"error": repr(e)[:300], "halves": False}

    m4_spec = {k: data[k] for k in ("mz", "intensity", "precursor", "adduct")} | {"cond": COND3["tr"]}
    m4_keep = np.array([M4_E180_KEEP if k in TIER_A_KEYS else 1.0 for k in keys_])
    # checkpoint subset: every NP-proxy(S) and N-lib(S) molecule (or slice-(b) S when N-lib is folded)
    ck_ids = NP_S | (NONA_S if FOLD_NLIB else NLIB_S)
    ck = np.flatnonzero(truth.molecule_id.isin(ck_ids).to_numpy())

    def pf_plain(sims, masses, k=25):
        """Plain first-stage lists with tier A removed (checkpoint scoring and standalone first stages)."""
        lst = rank_from_similarity(cp, pool, sims, masses, k=k + 200, prior=-1e3 * SYN_A.astype(np.float32))
        return {m: [i for i in l if i >= len(SYN_A) or not SYN_A[i]][:k] for m, l in lst.items()}

    def make_score(device):
        def score(model):  # checkpoint criterion: composite4 of the model's own penalty-first ranking
            H = m1.spectrum_vectors(model, va_mz, va_in, va_prec, va_add, COND3["va"], device)
            q = m1.query_vectors(model, [m1_val_sets[i] for i in ck], H, device)
            masses = m1_val_mass.iloc[ck]
            sims = m1.window_cosine(model, pool_fp, pool_mass_m1, masses, q, device, PPM)
            return composite_of(comp_rr(pf_plain(sims, masses)))
        return score

    runs, errors = {"m4_block": {}, "m4_style": {}}, {}

    def train_arm(name, device):
        if name == "m4_style" and RS is None:
            return
        for seed in M4_SEEDS:
            try:
                torch.manual_seed(seed)
                model = m1.ConditionedRetriever(**M4_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS, n_cond=3)
                model, hist = m1.train_retriever(
                    model, m4_spec, m4_grp, keys_, key_index, pool_fp, pool_mass_m1, device, epochs=M4_EPOCHS,
                    batch=256, n_neg=M4_NEG, lr=5e-4, ppm=PPM, aux_weight=M4_BCE, max_minutes=M4_MAX_MIN, seed=seed,
                    keep_prob=m4_keep, score_fn=make_score(device), n_iso=M4_ISO, banned=BANNED, augment=M4_AUG,
                    ce_drop=M4_CE_DROP, stratum=STRATUM, restyle=RS if name == "m4_style" else None,
                    log=lambda r, s=seed: print(f"{name} seed {s}:", r, flush=True))
                runs[name][seed] = (model, hist.assign(seed=seed))
            except Exception as e:
                traceback.print_exc()
                errors[f"{name}_seed{seed}"] = repr(e)[:300]

    n_m4 = sum(p.numel() for p in m1.ConditionedRetriever(**M4_KW, n_adducts=cp.N_ADDUCTS, fp_bits=cp.FP_BITS,
                                                          n_cond=3).parameters())
    stamp(f"member 1: arch 4 {n_m4 / 1e6:.1f}M parameters x seeds {M4_SEEDS} x 2 arms, {len(train_rows):,} training "
          f"spectra, {int(BANNED.sum()):,} validation structures banned as negatives")
    if len(DEVS) >= 2:  # GPU 0: blocked, GPU 1: blocked + restyling
        threads = [threading.Thread(target=train_arm, args=("m4_block", DEVS[0])),
                   threading.Thread(target=train_arm, args=("m4_style", DEVS[1]))]
        [t.start() for t in threads]
        [t.join() for t in threads]
    else:
        train_arm("m4_block", DEV)
        train_arm("m4_style", DEV)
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
        results[name] = {"model": model, "members": members, "hist": hist,
                         "Hv": m1.spectrum_vectors(model, va_mz, va_in, va_prec, va_add, COND3["va"], d),
                         "Ht": m1.spectrum_vectors(model, te_mz, te_in, te_prec, te_add, COND3["te"], d)}
        M1_INFO[name] = {"seeds": seeds_ok, "per_seed_best_ckpt": {str(s): round(float(by_seed[s][1].val_mrr.max()), 4)
                                                                   for s in seeds_ok},
                         "epochs": {str(s): int(len(by_seed[s][1])) for s in seeds_ok},
                         "minutes": {str(s): float(by_seed[s][1].minutes.max()) for s in seeds_ok}}
        torch.save({"kwargs": {**M4_KW, "n_adducts": cp.N_ADDUCTS, "fp_bits": cp.FP_BITS, "n_cond": 3},
                    "seeds": seeds_ok, "strata": M1_INFO["strata"], "restyle": M1_INFO["restyle"],
                    "states": [{k: v.cpu() for k, v in by_seed[s][0].state_dict().items()} for s in seeds_ok]},
                   f"{OUT}/m1_artifact/arch4_{name}.pt")
    if not results:
        raise RuntimeError(f"both arms failed: {errors}")
    M1 = results
    M1_INFO.update({"params_M": round(n_m4 / 1e6, 2), "errors": errors})
    print("member 1 training:", {k: v for k, v in M1_INFO.items() if k != "restyle"})
    stamp("member 1 training done")
except Exception as exc:  # Member 1's models must not cost the run
    traceback.print_exc()
    M1 = None
    M1_INFO["error"] = repr(exc)[:300]
    print("MEMBER 1 MODELS SKIPPED:", M1_INFO["error"])
'''

SCORE_CELL = r'''# ---- Member 1: Arch 4 arms and the v3 control, penalty-first first stages, fusion weight, leak probe ----
import glob

NOT_A = ~SYN_A


def pf_ranking(name, split, k=25):
    """``ranking`` (team priors, explanation weight) with tier A removed: penalty-first first-stage lists."""
    masses, expl = (val_mass, EXPL_VAL) if split == "val" else (test_mass, EXPL_TEST)
    prior = BETA * trusted - 1e3 * SYN_A.astype(np.float32)
    if not USE_PC:
        prior = prior - 1e3 * PC_ONLY
    if split == "test":
        prior = prior - 1e3 * HAS_FI
    extra_fn = (lambda m, i: W_EXPL * (expl[m] - 1.0)) if W_EXPL else None
    lst = rank_from_similarity(cp, pool, SIMS[(name, split)], masses, k=k + 200, prior=prior, extra=extra_fn)
    return {m: [i for i in l if i >= len(SYN_A) or not SYN_A[i]][:k] for m, l in lst.items()}


def tier_a_top1(name):
    """Pre-penalty share of test top-1 that is tier A, and the tier-A share of the windows (reported only)."""
    lists = ranking(name, "test", BETA, W_EXPL, USE_PC)
    top = np.mean([bool(SYN_A[lists[m][0]]) if len(lists[m]) and lists[m][0] < len(SYN_A) else False
                   for m in test_mass.index])
    lo, hi = m1.window_bounds(pool_mass_arr, test_mass.to_numpy(), PPM)
    base = np.mean([SYN_A[a:b].mean() if b > a else 0.0 for a, b in zip(lo, hi, strict=True)])
    return round(float(top), 4), round(float(base), 4)


GATES, STAND, OUTS = {}, {}, {}
try:
    if M1 is None:
        raise RuntimeError("member 1 models not trained")

    def windows_of(model, Hs, d):
        out = {}
        for split, sets_, H, masses in (("val", val_sets, Hs[0], val_mass), ("test", test_sets, Hs[1], test_mass)):
            q = m1.query_vectors(model, sets_, H, d)
            out[split] = {"q": q, "cos": m1.window_cosine(model, pool_fp, pool_mass_arr, masses, q, d, PPM)}
        return out

    for name, r in M1.items():
        OUTS[name] = windows_of(r["model"], (r["Hv"], r["Ht"]), next(r["model"].parameters()).device)
    # control at no GPU cost: v3's Arch 3 core (attach the m1-casmi-v3 output)
    V3 = None
    v3_paths = glob.glob("/kaggle/input/**/m1_artifact/arch3_m3_core.pt", recursive=True)
    if v3_paths:
        ck_ = torch.load(v3_paths[0], map_location="cpu", weights_only=False)
        d0 = DEVS[0]
        mem = []
        for st in ck_["states"]:
            mm = m1.ConditionedRetriever(**ck_["kwargs"]).to(d0).eval()
            mm.load_state_dict(st)
            mem.append(mm)
        V3 = mem[0] if len(mem) == 1 else m1.RetrieverEnsemble(mem).to(d0).eval()
        Hs = (m1.spectrum_vectors(V3, va_mz, va_in, va_prec, va_add, COND3["va"], d0),
              m1.spectrum_vectors(V3, te_mz, te_in, te_prec, te_add, COND3["te"], d0))
        OUTS["v3_core"] = windows_of(V3, Hs, d0)
    else:
        print("v3 control skipped: the m1-casmi-v3 output (arch3_m3_core.pt) is not attached")
    MODELS = {n: (M1[n]["model"] if n in M1 else V3) for n in OUTS}

    for name, o in OUTS.items():
        for split in ("val", "test"):
            SIMS[(name, split)] = o[split]["cos"]
        STAND[name] = m4_metrics(pf_ranking(name, "val"), ci=True)
        STAND[name]["tier_A_top1_pre_penalty"], STAND[name]["tier_A_base_rate"] = tier_a_top1(name)
    for name in ("clip", tune_on, "fused"):
        if (name, "val") in SIMS:
            STAND[name] = m4_metrics(pf_ranking(name, "val"))
            STAND[name]["tier_A_top1_pre_penalty"], STAND[name]["tier_A_base_rate"] = tier_a_top1(name)
    print("standalone penalty-first first stages:", STAND)

    # arm choice (C's rule): restyling only if it halves the distance, keeps NP(S) and wins by > 0.01
    chosen = "m4_block" if "m4_block" in OUTS else "m4_style"
    if "m4_style" in OUTS and "m4_block" in OUTS:
        s_, b_ = STAND["m4_style"], STAND["m4_block"]
        if (M1_INFO["restyle"]["halves"] and s_["np_S"] >= b_["np_S"] - 0.005
                and s_["composite"] > b_["composite"] + 0.01):
            chosen = "m4_style"
    arm = chosen
    if "v3_core" in OUTS and STAND["v3_core"]["composite"] > STAND[chosen]["composite"] + 0.005:
        chosen = "v3_core"  # B: the control stands in and must pass the same gates
    M1_USE = [chosen]

    # penalty-first first stages: team (MLP + transformer) and team + the chosen model, z over non-A candidates
    W_TEAM = CLIP_INFO.get("fuse_weight", 0.0) if CLIP is not None else 0.0
    team_parts = [SIMS[(tune_on, s)] for s in ("val", "test")]
    clip_parts = [SIMS[("clip", s)] for s in ("val", "test")] if CLIP is not None else None
    for j, split in enumerate(("val", "test")):
        ws = [team_parts[j]] + ([clip_parts[j]] if clip_parts else [])
        SIMS[("pf_team", split)] = m1.masked_zfuse(ws, [1.0] + ([W_TEAM] if clip_parts else []), NOT_A)
    rrs, fuse_grid = {}, {}
    for w in M4_FUSE:
        ws = [team_parts[0]] + ([clip_parts[0]] if clip_parts else []) + [SIMS[(chosen, "val")]]
        SIMS[("pf_try", "val")] = m1.masked_zfuse(ws, [1.0] + ([W_TEAM] if clip_parts else []) + [w], NOT_A)
        lists = pf_ranking("pf_try", "val")
        rrs[w], fuse_grid[w] = comp_rr(lists), m4_metrics(lists)
    del SIMS[("pf_try", "val")]
    W4, _ = one_se_pick(list(M4_FUSE), rrs)
    for j, split in enumerate(("val", "test")):
        ws = [team_parts[j]] + ([clip_parts[j]] if clip_parts else []) + [SIMS[(chosen, split)]]
        SIMS[("pf_m1", split)] = m1.masked_zfuse(ws, [1.0] + ([W_TEAM] if clip_parts else []) + [W4], NOT_A)

    # G2 leak probe: logistic fingerprint probe of tier-A-likeness, Spearman with each model over non-A candidates
    rng_p = np.random.default_rng(7)
    a_rows, o_rows = np.flatnonzero(SYN_A), np.flatnonzero(~SYN_A)
    n_p = min(30000, len(a_rows), len(o_rows))
    tr_rows = np.concatenate([rng_p.choice(a_rows, n_p, replace=False), rng_p.choice(o_rows, n_p, replace=False)])
    y_p = torch.as_tensor(np.r_[np.ones(n_p), np.zeros(n_p)], dtype=torch.float32, device=DEVS[0])
    X_p = m1.unpack(torch.as_tensor(pool_fp[tr_rows], device=DEVS[0])).float()
    probe = torch.nn.Linear(X_p.shape[1], 1).to(DEVS[0])
    opt_p = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-5)
    for _ in range(200):
        opt_p.zero_grad()
        loss_p = torch.nn.functional.binary_cross_entropy_with_logits(probe(X_p).squeeze(1), y_p)
        loss_p.backward()
        opt_p.step()
    win_rows = np.unique(np.concatenate([np.asarray(SIMS[(chosen, "test")][m][0]) for m in test_mass.index] + [
        np.asarray(SIMS[(chosen, "val")][m][0]) for m in val_mass.index]))
    PROBE = np.zeros(len(pool), dtype=np.float32)
    with torch.no_grad():
        for s0 in range(0, len(win_rows), 65536):
            rows_ = win_rows[s0:s0 + 65536]
            PROBE[rows_] = probe(m1.unpack(torch.as_tensor(pool_fp[rows_], device=DEVS[0])).float()).squeeze(
                1).cpu().numpy()
    del X_p
    val_nontims = [m for m, t in zip(truth.molecule_id, queries.assign(t=TIMS["va"]).groupby("molecule_id").t.mean()
                                     .reindex(truth.molecule_id), strict=True) if t < 0.5]
    RHO = {}
    for n in list(OUTS) + (["clip"] if CLIP is not None else []):
        RHO[n] = {"test": round(m1.spearman_by_window(SIMS[(n, "test")], PROBE, NOT_A), 4),
                  "val_non_timsTOF": round(m1.spearman_by_window({m: SIMS[(n, "val")][m] for m in val_nontims},
                                                                 PROBE, NOT_A), 4)}
    g2_ok = True
    if "clip" in RHO:
        g2_ok = g2_ok and RHO[chosen]["test"] <= RHO["clip"]["test"] + 0.02
    if "v3_core" in RHO and chosen != "v3_core":
        g2_ok = g2_ok and RHO[chosen]["test"] <= RHO["v3_core"]["test"] - 0.02
    GATES["G2_no_leak"] = {"model": chosen, "rho_A": RHO, "pass": bool(g2_ok)}
    M1_INFO.update({"standalone": STAND, "arm": arm, "chosen": chosen, "use": M1_USE, "team_fuse_weight": W_TEAM,
                    "m4_fuse_weight": W4, "fuse_grid": {str(k): v for k, v in fuse_grid.items()},
                    "gates": GATES})
    print(f"member 1 uses {chosen} (arm {arm}); fusion weight {W4}: {fuse_grid[W4]} vs team {fuse_grid[0.0]}")
    print("leak probe rho_A:", RHO, "| G2", GATES["G2_no_leak"]["pass"])
    stamp("member 1 scoring done")
except Exception as exc:
    traceback.print_exc()
    M1, M1_USE = None, []
    M1_INFO["score_error"] = repr(exc)[:300]
    print("MEMBER 1 SCORING SKIPPED:", M1_INFO["score_error"])
'''

PF_CELL = r'''# ---- Member 1: penalty-first rerankers (team-only and with Arch 4), gates G0-G4, the three submission files ----
import shutil


def pf_lineups(first, split, k):
    """Penalty-first line-ups: the top k of the first stage after removing tier A (validation: non-A answers)."""
    lists = pf_ranking(first, split, k=k)
    if split == "val":
        lists = {m: l for m, l in lists.items() if m in NONA}
    return lists


def pf_first_scores(first, split, mol, cand):
    idx, tan = SIMS[(first, split)][mol]
    expl = (EXPL_VAL if split == "val" else EXPL_TEST)[mol]
    out = np.full(len(cand), -1.0)
    if len(idx):
        pos = np.asarray(cand) - idx[0]
        ok = (pos >= 0) & (pos < len(idx))
        p = pos[ok]
        out[ok] = tan[p] + BETA * trusted[np.asarray(cand)[ok]] + W_EXPL * (expl[p] - 1.0)
    return out


def pf_table(first, split, cands, libs, cvec, mvec):
    sets_, frame, mzs, ins, masses, probs = (
        (val_sets, queries, va_mz, va_in, val_mass, pv) if split == "val"
        else (test_sets, test, te_mz, te_in, test_mass, pt))
    adducts, modes = frame.adduct.astype(str).to_numpy(), frame.ionization_mode.astype(str).to_numpy()
    precs = frame.precursor_mz.to_numpy(float)
    tables = []
    for i, (rows, (mol, mass)) in enumerate(zip(sets_, masses.items(), strict=True)):
        if mol not in cands:
            continue
        cand = np.asarray(cands[mol])
        ev = rr.spectrum_evidence(rows, mzs, ins, precs, adducts, modes)
        lib_c = libs[mol][np.array([LIBPOS[(split, mol)][c] for c in cand], dtype=np.int64)] if len(cand) else \
            np.zeros(0)
        t = rr.lineup_features(cand, pf_first_scores(first, split, mol, cand),
                               {m: probs[m][i] for m in rr.METHODS}, pool_fp, pool_smiles, pool_formula,
                               pool_mass_arr, mass, ev, STRUCT, lib_c)
        parts = [t.reset_index(drop=True)]
        if DOC is not None:
            kp = DOC["key_pop"](i if split == "val" else DOC["n_val"] + i)
            parts.append(rr.doc_features(pool_keys[cand], pool_formula[cand], kp))
        if CLIP is not None:
            sim = np.mean([M[np.searchsorted(U, cand)] @ q[split][i] for (U, M), q in zip(cvec, CLIP["q"],
                                                                                            strict=True)], axis=0)
            parts.append(rr.clip_features(sim, pool_formula[cand]))
        if mvec is not None:
            U1, V1M = mvec
            s1 = V1M[np.searchsorted(U1, cand)] @ OUTS[M1_USE[0]][split]["q"][i]
            parts.append(m1.natural_features(f"{M1_USE[0]}_sim", s1, ~SYN_B[cand]))
        t = pd.concat(parts, axis=1)
        t.insert(0, "cand", cand)
        t.insert(0, "group", mol)
        tables.append(t)
    tab = pd.concat(tables, ignore_index=True)
    if split == "val":
        tab["label"] = (pool_keys[tab.cand.to_numpy()] == tab.group.map(
            dict(zip(truth.molecule_id, truth.true_key, strict=True))).to_numpy()).astype(int)
    return tab


def pf_zscore(table, s):
    g = table.assign(s=s).groupby("group").s
    return ((table.assign(s=s).s - g.transform("mean")) / (g.transform("std") + 1e-6)).to_numpy()


def pf_lists(table, score, k=25):
    t = table.assign(s=score).sort_values(["group", "s"], ascending=[True, False], kind="stable")
    return {m: g.cand.tolist()[:k] for m, g in t.groupby("group", sort=False)}


def masked_crossfit(table, feats, m1_feats, frac=0.5, seed=3):
    """Out-of-fold scores with Member 1's features masked (NaN) for a random share of the training line-ups."""
    out = np.full(len(table), np.nan)
    fold = rr.folds(table["group"].to_numpy(), 5)
    rng_m = np.random.default_rng(seed)
    grp = table.group.unique()
    masked = set(grp[rng_m.random(len(grp)) < frac])
    tm = table.copy()
    tm.loc[tm.group.isin(masked), m1_feats] = np.nan
    for f in range(5):
        tr_, te_ = tm[fold != f], fold == f
        if tr_.label.sum() == 0 or te_.sum() == 0:
            continue
        out[te_] = rr.predict(rr.fit(tr_, feats, 0), table[te_], feats)
    return out, tm


def gain_share(models, feats, m1_feats):
    imp = pd.Series(np.mean([m.feature_importance("gain") for m in models], axis=0), index=feats)
    return float(imp[[f for f in m1_feats if f in imp.index]].sum() / max(imp.sum(), 1e-9)), imp


def finish_test(lists_nonA, first):
    """Penalty-first test lists: reranked non-A candidates, tier A appended from the first stage, tier B demoted."""
    full = ranking(first, "test", BETA, W_EXPL, USE_PC, k=TEST_K)  # same first stage, tier A in place
    out = {}
    for m, l in lists_nonA.items():
        tail = [i for i in full[m] if i < len(SYN_A) and SYN_A[i] and i not in l]
        out[m] = list(l) + tail
    for m in test_mols:
        if m not in out:
            out[m] = full[m]
    return demote_syn(out)


PF = {"error": None}
try:
    if "error" in RERANK:
        raise RuntimeError(f"team reranker failed: {RERANK['error']}")
    shutil.copy(f"{OUT}/submission.csv", f"{OUT}/sub_team_standard.csv")
    K = RERANK_K
    firsts = ["pf_team"] + (["pf_m1"] if M1 is not None and M1_USE else [])
    LINE = {(f, s): pf_lineups(f, s, K if s == "val" else max(K, TEST_K)) for f in firsts for s in ("val", "test")}
    # union of candidates per molecule: library scores, bond tables and vectors computed once
    LIBPOS, union = {}, {"val": {}, "test": {}}
    for s in ("val", "test"):
        mols = set().union(*[LINE[(f, s)].keys() for f in firsts])
        for m in mols:
            u = sorted(set().union(*[set(LINE[(f, s)].get(m, [])) for f in firsts]))
            union[s][m] = u
            LIBPOS[(s, m)] = {c: j for j, c in enumerate(u)}
    lib_val = cp.SpectralLibrary(DATA, meta, lib_mask, pool, val_mass.to_numpy(), ppm=PPM)
    LIBS_V = candidate_lib_scores(cp, pool, lib_val, queries, va_mz, va_in, union["val"])
    del lib_val
    lib_test = cp.SpectralLibrary(DATA, meta, np.ones(len(meta), dtype=bool), pool, test_mass.to_numpy(), ppm=PPM)
    LIBS_T = candidate_lib_scores(cp, pool, lib_test, test, te_mz, te_in, union["test"])
    del lib_test
    all_u = np.unique(np.concatenate([np.asarray(c, dtype=np.int64) for s in union for c in union[s].values()]))
    missing = sorted({pool_smiles[i] for i in all_u} - set(STRUCT))
    if missing:
        STRUCT.update(rr.precompute_structures(missing))
    CVEC2 = ([ct.molecule_vectors(mm, pool_fp, all_u, next(mm.parameters()).device) for mm in CLIP["models"]]
             if CLIP is not None else None)
    MVEC = None
    if M1 is not None and M1_USE:
        mdl = MODELS[M1_USE[0]]
        MVEC = m1.molecule_vectors(mdl, pool_fp, all_u, next(mdl.parameters()).device)
    stamp(f"penalty-first: line-ups for {firsts}, {len(all_u):,} candidates, {len(missing):,} new bond tables")
    TABS = {}
    for f in firsts:
        TABS[(f, "val")] = pf_table(f, "val", LINE[(f, "val")], LIBS_V, CVEC2, MVEC)
        TABS[(f, "test")] = pf_table(f, "test", LINE[(f, "test")], LIBS_T, CVEC2, MVEC)
    stamp("penalty-first: features done")
    PF_FEATS = list(FEATS)
    M1F = m1.natural_feature_names(f"{M1_USE[0]}_sim") if MVEC is not None else []
    RES = {}

    def run(first, feats, tag, mask_m1=False):
        tv, tt = TABS[(first, "val")], TABS[(first, "test")]
        if mask_m1:
            oof, tv_fit = masked_crossfit(tv, feats, M1F)
        else:
            oof, tv_fit = rr.cross_fit(tv, feats), tv
        zv = pf_zscore(tv, oof)
        cur = trusted[tv.cand.to_numpy()]
        val_lists = pf_lists(tv, zv + B2_BONUS * cur)
        bag = rr.fit_bag(tv_fit, feats, RR_SEEDS)
        st = pf_zscore(tt, rr.predict(bag, tt, feats))
        st = st + B2_BONUS * trusted[tt.cand.to_numpy()] - 1e3 * HAS_FI[tt.cand.to_numpy()]
        test_lists = finish_test(pf_lists(tt, st, k=TEST_K), first)
        share, imp = gain_share(bag, feats, M1F)
        RES[tag] = {"val": val_lists, "test": test_lists, "metrics": m4_metrics(val_lists), "rr": comp_rr(val_lists),
                    "m1_gain_share": round(share, 4), "top_features": imp.sort_values(ascending=False).head(10)
                    .round(0).to_dict()}
        stamp(f"penalty-first reranker {tag}: {RES[tag]['metrics']} | member 1 gain share {share:.3f}")

    run("pf_team", PF_FEATS, "team_pf")
    if MVEC is not None:
        run("pf_m1", PF_FEATS, "m1_fusion_only")
        run("pf_m1", PF_FEATS + M1F, "m1_full")
        pick, comps = one_se_pick(["m1_fusion_only", "m1_full"], {t: RES[t]["rr"] for t in RES})
        G3 = {"one_se": comps, "picked": pick, "gain_share": RES["m1_full"]["m1_gain_share"]}
        if pick == "m1_full" and RES["m1_full"]["m1_gain_share"] > 0.4:
            run("pf_m1", PF_FEATS + M1F, "m1_masked", mask_m1=True)
            G3["gain_share_masked"] = RES["m1_masked"]["m1_gain_share"]
            pick = "m1_masked" if RES["m1_masked"]["m1_gain_share"] <= 0.4 else "m1_fusion_only"
        G3.update({"final": pick, "pass": bool(pick == "m1_fusion_only" or RES[pick]["m1_gain_share"] <= 0.4)})
        GATES["G3_reranker"] = G3
        M1_PICK = pick

    # team-only standard: v10's reranked validation lists, penalised as v10 submits them (demote_syn inside)
    std_val = dict(val_rank["reranked"])
    RES["team_standard"] = {"metrics": m4_metrics(std_val), "rr": comp_rr(std_val)}
    GATES["G0_pipeline"] = {"team_pf": RES["team_pf"]["metrics"]["composite"],
                            "team_standard": RES["team_standard"]["metrics"]["composite"],
                            "pass": bool(RES["team_pf"]["metrics"]["composite"]
                                         >= RES["team_standard"]["metrics"]["composite"] - 0.005)}
    if MVEC is not None:
        a_, b_ = RES[M1_PICK]["rr"], RES["team_pf"]["rr"]
        common = [m for m in a_.index if m in b_.index]
        d = (a_[common] - b_[common])
        held = [m for m in common if m in NP_R | NLIB_R]
        boot = np.random.default_rng(13).choice(d.to_numpy(), size=(2000, len(d))).mean(1)
        np_s = d[[m for m in common if m in NP_S]].mean()
        np_r = d[[m for m in common if m in NP_R]].mean()
        GATES["G1_labelled"] = {"gain_R": round(float(d[held].mean()), 4), "gain_all": round(float(d.mean()), 4),
                                "lower_95": round(float(np.quantile(boot, 0.025)), 4),
                                "np_S": round(float(np_s), 4), "np_R": round(float(np_r), 4),
                                "pass": bool(d[held].mean() >= 0.01 and np.quantile(boot, 0.025) > -0.005
                                             and np_s >= 0 and np_r >= 0)}
        t_new, t_old = RES[M1_PICK]["test"], RES["team_pf"]["test"]
        changed = [m for m in test_mols if t_new[m][0] != t_old[m][0]]
        inside = [m for m in changed if t_new[m][0] in t_old[m][:5]]
        GATES["G4_trust_region"] = {"changed": len(changed), "inside_team_top5": len(inside),
                                    "pass": bool(8 <= len(changed) <= 80
                                                 and len(inside) >= 0.7 * max(len(changed), 1))}
        v_new, v_old = RES[M1_PICK]["val"], RES["team_pf"]["val"]
        np_ids = [m for m in NP_S | NP_R if m in v_new and m in v_old]
        rate_np = np.mean([v_new[m][0] != v_old[m][0] for m in np_ids]) if np_ids else float("nan")
        M1_INFO["regime_ratio"] = {"test": round(len(changed) / max(len(test_mols), 1), 4),
                                   "np_proxy": round(float(rate_np), 4),
                                   "ratio": round(len(changed) / max(len(test_mols), 1) / max(rate_np, 1e-9), 3)}

    for tag, fname in (("team_pf", "sub_team_pf.csv"), (M1_PICK if MVEC is not None else None, "sub_m1_pf.csv")):
        if tag is None:
            continue
        rk = dedupe_official(RES[tag]["test"], pool, k=25, log=stamp) if HAS_RDKIT else RES[tag]["test"]
        cp.write_submission(rk, pool, test, path=f"{OUT}/{fname}")
    m1_go = MVEC is not None and all(GATES.get(g, {}).get("pass") is True
                                     for g in ("G0_pipeline", "G1_labelled", "G2_no_leak", "G3_reranker",
                                               "G4_trust_region"))
    choice = M1_SUBMIT
    if choice == "auto":
        choice = "m1_pf" if m1_go else "team_pf" if GATES["G0_pipeline"]["pass"] else "team_standard"
    src_file = {"m1_pf": "sub_m1_pf.csv", "team_pf": "sub_team_pf.csv", "team_standard": "sub_team_standard.csv"}[
        choice]
    shutil.copy(f"{OUT}/{src_file}", f"{OUT}/submission.csv")
    PF = {"results": {t: {k: v for k, v in r.items() if k in ("metrics", "m1_gain_share", "top_features")}
                      for t, r in RES.items()}, "choice": choice, "m1_go": m1_go}
except Exception as exc:
    traceback.print_exc()
    PF = {"error": repr(exc)[:300], "choice": "team_standard"}
    if os.path.exists(f"{OUT}/sub_team_standard.csv"):
        shutil.copy(f"{OUT}/sub_team_standard.csv", f"{OUT}/submission.csv")
    print("PENALTY-FIRST SKIPPED:", PF["error"])
M1_INFO.update({"gates": GATES, "penalty_first": PF})
with open(f"{OUT}/m7_results/summary.json") as f:
    s_ = json.load(f)
s_["member1"] = M1_INFO
with open(f"{OUT}/m7_results/summary.json", "w") as f:
    json.dump(s_, f, indent=2, default=str)
print("member 1 gates:", json.dumps(GATES, default=str))
print("penalty-first results:", json.dumps(PF.get("results"), default=str))
print(f"SUBMISSION FILE: {PF.get('choice')} | MEMBER 1 {'GO' if PF.get('m1_go') else 'NO-GO'}")
'''
