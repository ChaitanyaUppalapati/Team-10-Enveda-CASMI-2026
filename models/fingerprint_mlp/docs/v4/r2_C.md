# Round 2, debater C: rebuttal and revised joint design

## Accept / reject
- **Fact fix (A):** NP-proxy queries are uniformly timsTOF (competition_summary.md), so A's "timsTOF ∩ non-A" slice is
  essentially NP-proxy. B is right that NP-proxy matches test in spectra, not in line-ups.
- **Strata:** I accept A and B's split, tier A vs the rest. Tier B is not tied to an instrument, so I drop my A∪B
  stratum.
- **Selection slice:** slice (b) scored with `demote_syn` is perverse. With tier B demoted below naturals, a model
  scores higher on a tier-B answer by keeping naturals *out* of the top 25. B's version (tier A removed only) is safe,
  but ~70% of it rewards recognising tier B. So I use a blend.
- **Arm 2:**
  - Accept B's restyling. It is the only proposal that touches my main risk (no timsTOF natural training queries), and
    NP-proxy can validate it.
  - Reject A's keep-0 arm: it drops ~2/3 of the molecules and the only timsTOF signal.
  - Withdraw my retrained control. Re-score v3's `arch3_m3_core.pt` instead.
- **Reranker:** accept A: `_sim` line-up features only, and a gain share above 0.4 triggers feature dropout. My
  NaN-for-synthetic rule is subsumed by removing tier A.
- **BCE 0.3 (A):** accept. BCE has no negatives, so stratification cannot block that path. Alpha is fixed at 0.
- **Gates:**
  - Report-only: the tier-A top-1 share (cross-stratum scores are never trained and never submitted), GDE, and my
    expected-delta bound (SE too large).
  - Kept: A's rho_A probe, my regime ratio, and a trust region measured against the same run's team-only penalty-first
    file, not v10.

## Joint spec (Arch 4)
- **Model:**
  - Arch 3 core: 1200/600 bins, 1536x4, flag-free FiLM, augmentation, CE drop 0.15, banned validation keys, e180 keep
    0.5, BCE 0.3.
  - Stratified InfoNCE: 63 window negatives (≤24 isomers) from the anchor's stratum sub-pool; cross-stratum in-batch
    logits masked.
- **Schedule:** 32 epochs, 3 seeds per GPU, ~25 min per seed (cap 40), ~75 min per T4.
- **Arms:**
  - GPU 0 = stratified.
  - GPU 1 = stratified + restyle (λ, γ chosen label-free against test statistics).
  - Use GPU 1 only if its stats distance halves AND its NP_pen(S) >= GPU 0's - 0.005 AND its composite beats GPU 0's by
    > 0.01.
- **Penalty-first pipeline (team-only and with Member 1 alike):**
  - Tier A is removed before z-fusion, line-ups, gaps and reranker training.
  - The reranker trains on non-A-answer molecules.
  - Fusion grid {0, 0.5, 1.0}.
- **Selection:** composite = 0.5 NP(S) + 0.25 N-lib + 0.25 slice(b).
  - N-lib = natural answers outside NP-proxy.
  - All three are scored with tier A removed and no tier-B demotion.
  - One-SE rule toward the least Member 1 influence.
  - Print n per slice; if N-lib has fewer than 150 molecules, fold its weight into slice(b).
- **Gates:**
  1. Composite >= team-only penalty-first + 0.01; NP(R) >= team-only - 0.01.
  2. rho_A(Arch 4, test non-A) <= rho_A(M7 clip) + 0.02.
  3. +M1 reranker set >= the best without M1 + 0.005; NP(S) down ≤ 0.01; gain share ≤ 0.4, else apply dropout and
     re-check. On failure: no M1 features; the first-stage weight still stands.
  4. Test / NP-proxy top-1 change rate from adding M1 ≤ 2.
  5. 8-80 of 400 top-1 changes against team-only penalty-first. Above 80, halve the weight, drop the features and
     re-check.
  6. Team-only penalty-first composite >= team-only standard, same run.
- **Files:**
  - The notebook writes `sub_team_standard.csv`, `sub_team_pf.csv` and `sub_m1_pf.csv`.
  - `M1_SUBMIT=auto` copies one to `submission.csv`: m1_pf if gates 1-6 pass, else team_pf if gate 6 passes, else
    team_standard.
  - Kaggle scores only `submission.csv`, so a cheap second version (`M1=0`, `M1_SUBMIT=team_pf`, ~2.5 h) is submitted
    the same day to separate the pipeline fix from the model effect.
- **Budget:** base ~2.5 h + training ~1.3 h (parallel) + re-score and the two reranker runs ~0.6 h = **~4.5 h**;
  ~7 h of the weekly GPU budget for the pair.
