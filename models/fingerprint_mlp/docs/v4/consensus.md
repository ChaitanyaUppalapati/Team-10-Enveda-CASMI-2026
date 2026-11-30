# Consensus draft (moderator synthesis of round 2): Arch 4 "stratum-blocked retriever, penalty-first" (m4)

## Agreed diagnosis
- The board gap (v3 0.316 vs v10 0.343) is about 1-2 SE; it is suggestive, not proven.
- The submitted decision is made **after** the synthetic penalty: rank the candidates that are not tier A. v3 and the
  reranker were trained and selected on "tier A against everything" (validation answers are 37.5% tier A, 44.1% tier B).
  - The flag-free encoder still reads timsTOF from the peaks: 92.8% tier-A test top-1, against a 52.6% base rate.
  - The reranker's top feature `m3_core_sim_gap` is measured against the line-up maximum, which on test is a tier-A
    structure that the penalty then removes. Every eligible candidate sits at a negative gap, a region learned as "not
    the answer".
  - NP-proxy is uniformly timsTOF, so it matches test in its spectra, but not in its line-ups. The penalty moved
    NP-proxy by +0.010 and changed test top-1 for 326 of 400.

## Model (both GPUs)
- **Arch 3 core:**
  - 1200/600 bins, 4 channels, flag-free FiLM (adduct, CE/100, CE-missing, polarity), 1536x4, emb 256, gated pool.
  - Augmentation: 15% drop, ±5 ppm, lognormal 0.2. CE dropout 0.15.
  - Held-out validation keys banned as negatives; enveda-180 keep 0.5.
- **BCE weight 0.3** (A; C and B accept). alpha fixed at 0.
- **Stratum-blocked InfoNCE:**
  - The strata copy the penalty's tiers (B's three-stratum proposal; it contains both A's and C's goals): {tier A},
    {tier B}, {N = other training + external}. An anchor's stratum is its positive's.
  - Window negatives come only from the anchor's stratum: isomer-first (up to 24), 63 in total. Draw 2x63, keep the
    first 63 valid, masked padding.
  - **Single-stratum batches** (A, B), so in-batch negatives never cross strata.
  - Fallback to two strata, {A} vs the rest, if N has fewer than 20k anchors or tier-B windows have a median of fewer
    than 8 valid negatives. Both numbers are printed.
- **Schedule:** 32 epochs, 3 seeds per arm, capped at 35 min per seed (at most 105 min per T4). Otherwise as Arch 3
  (AdamW 5e-4, warmup + cosine, batch 256).

## Arms
- **GPU 0:** blocked.
- **GPU 1:** blocked + B's test-matched timsTOF restyling, applied with p = 0.5 to stratum-N training spectra:
  - k ~ Poisson(lambda) chimeric peaks borrowed from another spectrum in the batch, at x U(0.02, 0.15) intensity;
  - intensity^gamma;
  - ±8 ppm jitter;
  - CE resampled from the test CE distribution.
- lambda in {0, 3, 6, 10} and gamma in {0.8, 1, 1.2} are fitted **label-free on CPU before training**: minimise the
  mean |standardised difference| to test spectra on 6 statistics (peak count, TIC fraction below m/z 150, fraction of
  peaks above the precursor, precursor-peak intensity, intensity entropy, base-peak m/z / precursor).
- GPU 1 is used only if (C) all three hold:
  - restyling halves the 6-statistic distance to test;
  - its NP(S) is at least GPU 0's - 0.005;
  - its composite beats GPU 0's by more than 0.01.
- **Control, at no GPU cost:** v3's `arch3_m3_core.pt` (attach the m1-casmi-v3 output), re-scored penalty-first.
  If it beats Arch 4 by more than 0.005 composite, it stands in as the Member 1 model and must pass the same gates (B).

## Penalty-first pipeline (team-only and with Member 1 alike)
- **Test:**
  - Tier A is removed from the windows before z-fusion, the top-100 line-ups, the gap features and the reranker.
  - Tier-B demotion at the end stays as in v10.
  - Tier A is appended after the 25 slots only where fewer than 25 non-A candidates exist, as v10's penalty does.
- **Validation:**
  - The reranker trains only on molecules with a non-tier-A answer, with tier A removed from their line-ups.
  - Fusion z-scores and Member 1 gaps are computed over the same tier-A-free windows.
- **Member 1 enters through two routes:**
  - **First stage:** z-fusion weight in {0, 0.5, 1.0}, picked by the one-SE rule toward the smallest weight.
  - **Reranker:** C's 4 features: sim and ll, each as rank and gap to the best natural candidate, NaN for tier-B
    candidates. Used only if the set passes the one-SE rule against the best set without them.
  - If Member 1's share of the LightGBM gain exceeds 0.4, mask its features for a random 50% of training queries and
    refit (A, B).

## Selection
- **composite4 = 0.5 x NP-proxy(S) + 0.5 x N-lib**, both scored as submitted (tier A removed, tier B demoted).
  - N-lib = validation molecules with a natural answer (neither tier A nor B), outside NP-proxy; about 290.
  - Natural answers make tier-B demotion safe here (C's perversity point applies only to tier-B answers).
  - If N-lib has fewer than 150 molecules, its weight moves to B's slice (b): non-A answers, with tier A removed and no
    tier-B demotion.
- Used for checkpoints (argmax), the arm choice, the fusion weight and the reranker set (one-SE rule toward the least
  Member 1 influence; the SE comes from a paired bootstrap over molecules).
- **Reported only:**
  - balanced MRR;
  - NP(R) with a CI;
  - slice (b) with its n;
  - the pre-penalty tier-A top-1 share and base rate;
  - seed disagreement.

## Gates (all computed in the notebook)
- **G0, pipeline fix:** team-only penalty-first composite4 >= team-only standard (v10 order, then penalty) - 0.005.
- **G1, labelled gain:** (team + Arch 4 PF) - (team-only PF), pooled over NP + N-lib:
  - at least +0.01;
  - paired 95% lower bound above -0.005;
  - neither NP half negative.
- **G2, no leak:** rho_A(Arch 4, test) <= rho_A(M7 clip, test) + 0.02.
  - rho_A is the mean over test molecules of the Spearman correlation, over their non-A window candidates, between the
    model's score and a logistic fingerprint probe of tier-A-likeness.
  - The probe is fitted on 100k pool rows, balanced between A and the rest.
- **G3, reranker:** Member 1's gain share <= 0.4 after the masking remedy. If it still fails, its reranker features
  are dropped and fusion alone is re-checked against G1.
- **G4, trust region:** 8-80 of 400 post-penalty test top-1 differ from team-only PF, and at least 70% of the new
  top-1s are inside team-only PF's top 5.
- **G5, regime ratio** (B, C): (share of test molecules whose PF top-1 changes when Member 1 is added) / (the same
  share on NP-proxy) <= 2.

## Files and submissions
- The notebook writes `sub_team_standard.csv`, `sub_team_pf.csv` and `sub_m1_pf.csv`. `M1_SUBMIT=auto` copies to
  `submission.csv`:
  - `sub_m1_pf.csv` if G0-G5 pass;
  - else `sub_team_pf.csv` if G0 passes;
  - else `sub_team_standard.csv`.
- **Submit decision:**
  - m1_pf chosen: submit it.
  - team_pf chosen: submit it as "pipeline fix only".
  - team_standard chosen: do not submit (that is v10, 0.343).
- To separate the pipeline fix from the model after an m1_pf submission, run one `M1=0` version (about 2.5 h) later.

## Budget
- Base pipeline about 2.5 h.
- Member 1 training about 1.3-1.75 h, in parallel on the two T4s.
- v3 re-score, probe, the team-only and Member 1 rerankers and the gates about 0.7 h.
- About 5 h in total, under the 9 h limit.

## Round 3 vote: A
ACCEPT WITH AMENDMENT.
- A1: change G5 (regime ratio) from a gate to "reported only". Why: with 250 NP-proxy molecules the denominator is a
  handful of changes, so the ratio is unstable, and a fix aimed at the test regime should move test more than
  NP-proxy. G4 already bounds the size of the change.
- A2: replace "run one M1=0 version later" with "when sub_m1_pf is submitted, submit sub_team_pf.csv from the same run
  the same day". Why: the file already exists, so the pipeline-vs-model split costs no GPU time (saves about 2.5 h)
  and comes from identical stage-1 models.

## Round 3 vote: B
ACCEPT WITH AMENDMENT.
- B1: G2 also requires rho_A(Arch 4, test) <= rho_A(v3 m3_core re-scored, test) - 0.02. Why: M7's transformer has
  the same shortcut, so matching it does not show the blocking worked; v3 re-scored is the paired baseline.
- B2: fit the restyling on the 6 statistics of the exact model inputs (the padded, truncated peak arrays), for test
  and stratum-N training spectra alike.

## Round 3 vote: C
ACCEPT WITH AMENDMENT.
- C1: Member 1 enters the reranker through `_sim` rank and gap to the best natural candidate only (2 features, NaN
  for tier B). Why: the fingerprint head has no negatives, so stratification cannot block its path; `_ll` would
  reopen the leak.
- C2: split N-lib into S/R halves with the same crc32 hash. Selection uses NP(S) + N-lib(S); G1's +0.01 must hold on
  NP(R) + N-lib(R), and its paired lower bound stays on the full pool. Why: testing on the selection data overstates
  the gain.

## Adopted (moderator)
All six amendments are compatible and adopted:
- **Reranker:** Member 1 adds 2 features (`_sim` rank and gap to the best natural candidate).
- **Selection:** composite4 = 0.5 NP(S) + 0.5 N-lib(S).
- **G1:** +0.01 on NP(R) + N-lib(R), with a paired lower bound over the full pool.
- **G2:** also against v3 re-scored.
- **Restyling:** statistics on the model inputs.
- **Regime ratio:** reported only.
- **Second submission:** `sub_team_pf.csv` is submitted from the same run on the same day as `sub_m1_pf.csv`, if
  Kaggle accepts a non-default output file; otherwise one `M1=0` version.

## Implementation notes (moderator)
- The two-strata fallback fires on this data: only 10,666 of 247,666 training molecules have a natural answer (fewer
  than 20k), and tier-B windows have a median of 5 valid same-stratum negatives (fewer than 8). Arch 4 therefore
  trains with strata {tier A} vs {tier B + natural}, as the fallback rule says. Restyling still uses the natural
  (penalty tier N) non-timsTOF spectra.
- The smoke run (300 validation molecules, 1-epoch models) exercised every path. Its gate values mean nothing at that
  size; the trained v3 control dominated the 1-epoch team models there.
