# Round 2, debater A: rebuttal and revised joint design

## Accept / reject
- **Strata: accept C's synthetic (A + B) vs natural** in place of my A vs rest. After the penalty, test is decided
  natural against natural. B stays top-1 only if it already is (6 of 400 test molecules), so B-vs-natural gradient
  buys little and is itself a provenance cue.
- **In-batch: accept B's single-stratum batches** in place of masking. Natural anchors are a minority, so a mask
  would leave them about 50 in-batch negatives instead of 255.
- **Arm 2: accept B's restyling and drop my keep-0 arm.** Once blocking removes the shortcut, keep-0 only tests
  "less timsTOF data". Restyling attacks the shift C names as the main risk (no timsTOF natural queries).
- **C's control: reject the GPU arm.** The v3 `arch3_m3_core.pt` checkpoint (attach the v3 output) re-scored
  penalty-first gives the paired control at zero GPU cost. Its schedule differs (24 epochs), which I accept.
- **Selection: accept C's composite4 = 0.5 NP(S)_pen + 0.5 N-lib_pen** over my non-A metric and B's slice.
  - Both of ours contain tier-B answers (44% of validation), which reward synthetic skill the penalty discards.
  - B's slice and the timsTOF ∩ natural slice are reported, not selected on.
  - **The one-SE "least Member 1 influence" rule is accepted for the fusion weight and the reranker set.** For
    checkpoints it is undefined, so take the argmax.
- **Reranker features: accept C's 4 features.** That is sim and ll, each as rank-in-line-up and gap to the best
  natural candidate, NaN for synthetic candidates. My feature-masking retrain is dropped as unnecessary. A
  gain-share <= 0.4 gate is kept.
- **Gates:**
  - Keep the pre-penalty tier-A share as a mechanism gate (B, A). C is right that it is never submitted, but it is
    the cleanest sign that blocking took (0.928 against a 0.526 base rate).
  - Drop B's COCONUT-share gate: NP-proxy answers are 96% PubChemLite, so COCONUT share says nothing about
    correctness.
  - Drop C's regime ratio and seed-disagreement gates: no calibrated threshold. Both are reported.

## Revised joint design (Arch 4)
- **Training (both GPUs):** Arch 3 core (1200/600 bins, 1536x4, emb 256, flag-free FiLM, augmentation, CE drop
  0.15, InfoNCE + 0.5 BCE, e180 keep 0.5, validation keys banned). Changes:
  - **Stratum-blocked contrast**, stratum = synthetic (PROV <= 1) or natural:
    - single-stratum batches;
    - window negatives drawn from the anchor's own stratum (isomer-first, masked padding).
  - **32 epochs, 3 seeds per arm, cap 35 min per seed**: about 25 min per seed, at most 105 min per T4.
- **GPU 0 = blocked. GPU 1 = blocked + B's restyling** (p = 0.5 on natural spectra).
  - lambda in {0, 3, 6, 10} and gamma in {0.8, 1, 1.2} are fit label-free on CPU before training, against the 6
    test-spectrum statistics.
  - G6 picks the arm. Within 0.01 composite4, take GPU 0.
- **Penalty-first pipeline** (team baseline and Member 1 alike):
  - Tier A is removed from the windows before z-fusion, line-ups, features and reranker training.
  - Tier-B demotion stays as in v10.
  - The reranker trains on validation molecules with non-A answers.
  - Member 1's z-scores and gaps are computed over natural candidates only.
  - Fusion grid {0, 0.5, 1.0}, chosen with the one-SE rule.
- **Two outputs:**
  - `submission_team_pf.csv`: team only, penalty-first.
  - `submission.csv`: team + Arch 4.
  - `submission_team_pf.csv` is submitted if its composite4 is at least v10-style's - 0.005 (both computed in the
    run). That alone measures the pipeline fix against 0.343.
  - `submission.csv` is submitted the same day only if G1-G5 pass. Otherwise the run's verdict is
    "pipeline fix only".
- **Gates (all in-notebook):**
  - **G1 mechanism:** pre-penalty test tier-A top-1 share <= base rate + 0.10.
  - **G2 no leak:** rho_A <= M7 clip's + 0.02. rho_A is the Spearman correlation, over natural test candidates,
    between Arch 4's score and a fingerprint logistic probe of A-likeness (100k pool rows).
  - **G3 labelled:**
    - team + Arch 4 minus team_pf (reranked, penalised) gains >= +0.01 NP on both S and R;
    - the paired lower bound on NP + N-lib is > -0.005;
    - Arch 4's composite4 is at least v3-control_pen - 0.005 (non-inferiority: validation cannot see the test
      regime, so G1/G2 carry the "better" claim).
  - **G4 reranker:** Arch 4's gain share is <= 0.4. Otherwise its features are dropped and fusion alone is kept,
    re-checked against G3.
  - **G5 trust region:** 8-80 of 400 post-penalty top-1 differ from team_pf, with >= 70% of the new top-1s inside
    team_pf's top 5.
  - **G6 restyling:** it halves the 6-statistic distance to test; otherwise use GPU 0.
- **Compute:**
  - base pipeline about 2.5 h;
  - Member 1 training about 1.75 h in parallel on the 2 T4s;
  - v3 re-score, probe, two rerankers and gates about 0.75 h;
  - total about 5 h, under the 9 h limit. A full run uses about 10 GPU-hours of the 25 left.
- **Expected:** penalty-first +0.00 to +0.02, Arch 4 a further +-0.02. P(beat 0.343) is about 40-50%, and the
  outcome is attributable because the two files are submitted separately.
