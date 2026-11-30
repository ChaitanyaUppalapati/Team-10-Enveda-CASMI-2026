# Round 1, debater A (metric learning / learning-to-rank): Arch 4 = "penalty-consistent stratified retriever"

## 1. Why v3 lost on the board
- **Noise first.** 0.027 on ~125 molecules: ~40 molecules moving rr by ~0.5 gives a paired SD of about 0.025
  (~1 sigma), and v1/v3 share the Member 1 reranker block, so the three submissions are not independent. A real but
  small effect, not proof.
- **Favoured mechanism: the model and the reranker are trained on a different decision than the one submitted.**
  The penalty makes the submitted decision "rank the non-tier-A candidates". Training and selection reward "rank tier A
  vs everything", and on validation that regime is triggered by timsTOF queries (enveda-180, answer tier A).
  - Encoder: the softmax keeps rewarding "timsTOF-looking spectrum -> A-like structure". Without the flag the encoder
    still reads instrument from the peaks: test pre-penalty tier-A top-1 is **92.8%** (v1 with the flag: 89.0%; base
    rate 52.6%). The bias table puts the scale of this direction at about +-2.5 logits. Among the survivors
    (mostly external), a timsTOF query then prefers the **most A-like** externals, which is the wrong prior for natural
    products. NP-proxy can't see this: its queries are mostly non-timsTOF (one-line check: the timsTOF share of
    NP-proxy).
  - Reranker: `m3_core_sim_gap` = s - max(line-up). On test the max is a tier-A structure for 93% of molecules, and
    that structure is then penalised, so the top feature (188k gain) is measured against a candidate that won't be
    submitted. On validation only ~38% of answers are tier A. That is a feature shift, and it hits exactly the features
    the reranker relies on most.
- **Check that would refute it (label-free, in the notebook):** fit a logistic "A-likeness probe" on fingerprint bits
  (tier A vs non-A pool rows, 100k sample). For every test window, compute the Spearman correlation between a model's
  score and the probe logit **over the non-A candidates only**; call it rho_A. Do the same for validation non-timsTOF
  queries. Prediction: v3's rho_A(test) is clearly above M7's and above its own rho_A(val, non-timsTOF). If v3's rho_A
  on test is no higher than M7's, the shortcut-leak explanation is refuted and noise or the reranker shift remains.
  Second check: the mean `m3_core_sim_gap` of the reranker's chosen candidate, test vs validation non-A-answer queries.

## 2. Training and selection
Principle: the penalty already decides A vs non-A, so the model should **never be trained to make that decision**.
It should get gradient only within a penalty stratum.
- **Strata:** S0 = tier A, S1 = everything else (B, other training structures, external). Use the same PROV array as v3.
- **Negatives (stratified softmax):** an S0 anchor draws its 63 window negatives (up to 24 isomers first) from S0
  only, and an S1 anchor from S1 only. Validation keys stay banned. Implementation: run `window_negatives` on the
  mass-sorted sub-pool `np.flatnonzero(stratum == s)` and map the indices back. The pool is mass-sorted, so the sub-pool
  is too.
- **In-batch negatives:** mask the off-diagonal in-batch logits where stratum(pos_i) != stratum(pos_j) (an extra
  `inb_mask` in `info_nce_masked`). Without this the shortcut leaks back through in-batch positives.
- Effect: "A-ness" becomes a constant inside every softmax, so its gradient is about zero. Enveda-180 spectra still
  teach timsTOF fragmentation (within-A isomer ranking), not "timsTOF -> synthetic".
- **Kept from v3:** everything else (architecture, bins, augmentation, CE dropout, optimiser, batch 256).
- **Changed:** BCE 0.5 -> 0.3, because the fingerprint head is the other path for A-like bits on timsTOF queries.
  Alpha fixed at 0. 36 epochs (the curve was still rising at 24), cap 45 min per seed, **3 seeds per arm**, about
  85-100 min per T4, inside 2.5 h.
- **Arms (one per GPU):**
  - GPU 0: stratified, e180 keep 0.5.
  - GPU 1: stratified, e180 keep 0 (no timsTOF training at all). This tests whether timsTOF exposure is worth anything
    once it can no longer carry the shortcut. Pick the arm on gate G2 first, then the selection metric.
- **Selection metric (replaces the composite):** PP = MRR@25 **after `demote_syn`**, on validation molecules whose
  answer is **not** tier A (about 62% of validation, NP-proxy included). Composite4 = 0.5 x PP(all non-A) +
  0.5 x PP(NP-proxy S). Also report PP on timsTOF ∩ non-A answers, with n: it is the only slice that resembles test.
  Use it for checkpoints, fusion weights and the reranker set. Reported with bootstrap CIs; NP(R) is never used to
  select.
- Rejected: adversarial/CORAL instrument invariance (instrument is confounded with chemistry); provenance-bias PoE
  (failed, NP 0.572); test-time adaptation (no trustworthy label-free objective on 400 molecules).

## 3. How it enters the pipeline
- **First stage:** z-fuse Arch 4 with the team stage-1, weight grid {0, 0.5, 1.0}. The cap of 1.0 is below v3's 1.5.
  z-scores are computed over **non-A candidates only**, and tier A is appended unchanged.
- **Reranker:** penalty-consistent line-up features. Compute `lineup_features` (rank, gap, iso_gap, z) over the
  line-up with tier A removed, for every model's features in Member 1's block (at minimum Arch 4's `_sim`; drop the
  `_ll` features). Train and select the reranker on non-A-answer validation molecules with tier A removed from their
  line-ups, so its training rows match the decision it makes on test. Run the same reranker **with and without**
  Arch 4 features in this run, so the comparison is like with like.
- Domination guard: if the Arch 4 features take over 40% of the reranker's total gain, retrain with them randomly
  masked to NaN for 50% of the queries (feature dropout), and keep whichever has the higher Composite4.

## 4. Go / no-go gates (all computable in-notebook)
- **G1 mechanism:** Arch 4's pre-penalty test tier-A top-1 share <= base rate + 0.15 (about 0.68; v3 was 0.928). If
  it fails, the stratification did not take.
- **G2 no leak:** rho_A(Arch 4, test non-A) <= rho_A(M7 clip, test) + 0.02, and rho_A(test) - rho_A(val
  non-timsTOF) <= 0.05.
- **G3 validation:** the fused PP(non-A) is at least the team's +0.01, and PP(NP-proxy R) is at least the team's
  -0.01 (CI reported).
- **G4 reranker:** the reranked Composite4 with Arch 4 features is at least the same reranker without them; Arch 4's
  gain share is <= 0.4.
- **G5 bounded change:** the post-penalty test top-1 differs from **v10's submission** for 8-80 of 400 molecules.
  Above 80, halve the fusion weight and drop the reranker features until it is <= 80. Validation can't justify a
  larger rewrite.
- **Fallback:** if G1 or G2 fails, submit v10 plus only the penalty-consistent reranker (no Arch 4 features).
  That variant on its own tests the reranker-shift half of the diagnosis.

## Expected effect, risk, uncertainty
- Expected: lower pre-penalty validation (irrelevant after the penalty), +0.01-0.02 PP(non-A), board about
  +0.01-0.03 over v10. That is within one public-noise sigma, so target the private board.
- Main risk: S1 anchors still see externals only as negatives, so an "unseen = wrong" prior survives inside S1
  (mostly a constant among externals, the bulk of the test survivors; G2 does not measure it). Secondary: the
  timsTOF ∩ non-A slice may be tiny (if n < 60, descriptive only).
