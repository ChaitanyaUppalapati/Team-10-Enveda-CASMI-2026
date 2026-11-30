# Debater B, debate 2 round 2

## Accept / reject
- **Strata.** Neither A's (A vs rest) nor C's (A+B vs natural) matches the penalty order (natural > B > A).
  - A's S1 still trains "non-timsTOF -> B over external" (bias table: B +2.37, external -2.65). That lifts drug-like externals in the submitted
    ordering.
  - **Use three strata = penalty tiers {A}, {B}, {N = PROV 2+3}.** Fall back to A's two strata if N has fewer than 20k anchors or B windows have
    a median below 8 valid negatives (both printed).
- **Accept** A's rho_A probe (it measures leakage among the survivors) and A's BCE 0.3.
- **Demote to reported:** the tier-A top-1 share (my G1, old gate 4). C is right that scores across strata are uncalibrated.
- **Reject A's keep-0 arm.** Once stratified, enveda-180 cannot carry the shortcut, and keep-0 discards the only timsTOF signal.
- **C's control: inference only.** Re-score the attached v3 `arch3_m3_core.pt` penalty-first rather than spend a GPU training a known loser.
- **Selection.** C's N-lib + NP(S) targets natural answers. A's PP(non-A) has about 4x the molecules, but 44% of them are tier B. Use C's composite
  as the objective and PP(non-A) as a guard (it may not drop more than 0.005). Accept C's one-SE rule for alpha, fusion and the reranker set.
- **Reranker.** Accept C's 4 features (sim and ll: rank and gap relative to the best natural; NaN for A/B) and A's gain cap of 0.4, remedied by
  masking the M1 features for 50% of queries. My 50% cap is withdrawn.
- **Gates dropped:** my natural-share gate (folded into the trust region), C's board-delta bound (too noisy), and seed disagreement (reported only).
  C's "+0.01 on both S and R" fails a true +0.01 too often; it becomes a pooled test.

## Arch 4 spec
- **Model:** the Arch 3 core with 3-stratum matched negatives and BCE 0.3.
  - Window negatives and in-batch logits stay within the anchor's stratum, isomers first.
  - Draw 2x63 and keep 63 valid (masked).
- **Arms:**
  - GPU 0 = stratified.
  - GPU 1 = stratified + test-matched timsTOF restyling of N spectra (chimeric peaks, intensity power, ±8 ppm, test-CE resampling). Its
    parameters are chosen label-free on 6 statistics of the test spectra.
  - Same seeds on both arms (a paired ablation). GPU 1 is used only if it halves the statistic distance and wins by at least one SE.
- **Schedule:** 32 epochs × 3 seeds, cap 35 min per seed (75-105 min per T4).
  - Notebook: base 2.5 h + M1 1.8 h + the extra re-scoring and second reranker (about 0.6 h), about 5 h in total.
- **Pipeline:** penalty-first everywhere.
  - Tier A is removed before z-fusion, line-ups and features.
  - The reranker is trained on validation molecules with a non-A answer, with tier A removed from their line-ups.
  - Fusion grid {0, 0.5, 1}.
- **Selection:** 0.5 × NP(S)_pen + 0.5 × N-lib_pen.
  - Report NP(R), the timsTOF ∩ non-A slice (with n) and NP-proxy's timsTOF share (this settles the A-vs-B disagreement).

## Gates (all computed in the notebook)
- **G0 pipeline fix:** team-only penalty-first reranked composite is at least team-only standard - 0.005.
- **G1 labelled:** team + Arch 4 minus team-only, reranked and penalised, on NP + N-lib pooled: at least +0.01, paired 95% lower bound above -0.005,
  and neither NP half negative.
- **G2 leak:** rho_A(Arch 4, test) is at most rho_A(M7 clip) + 0.02, and rho_A(test) - rho_A(val, non-timsTOF) is at most 0.05.
- **G3 trust region:** 8-60 test top-1 changes vs team-only penalty-first, at least 70% of them inside team-only's top 5.
- **G4:** C's regime ratio at most 2.
- **G5:** Arch 4's composite is at least v3-re-scored's; otherwise v3-re-scored stands in and must pass G1-G4.

## Files and submission
- Output: `submission.csv`, `alt_teamonly_penaltyfirst.csv` and `alt_teamonly_standard.csv` (the alternative files feed G3/G4).
- A different file needs a new version, i.e. a re-run with M1=0 (about 2.5 h).
- Decision table:
  - All gates pass: submit team + Arch 4.
  - G1-G5 fail but G0 passes: submit team-only penalty-first.
  - G0 fails: no submission (v10 already 0.343).
- If the first submission is at least 0.343, spend one M1=0 version to separate the pipeline fix from the model.
