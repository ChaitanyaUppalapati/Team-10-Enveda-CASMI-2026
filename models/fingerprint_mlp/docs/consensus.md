# Consensus draft (moderator synthesis of round 2): Arch 3 "Flag-free debiased retriever" (m3)

Agreed diagnosis (A, B, C in round 2): the main carrier of Arch 2's NP-proxy collapse (0.408) is the FiLM
instrument flag (cond[:,2], timsTOF ~= enveda-180 in training). Controls: M7 transformer 0.634, M4 MLP dual encoder
0.650, Arch 1 0.630 share the molecule tower / window negatives / channels but have no instrument input. Molecule-tower
and negative-provenance priors are second-order.

## Shared core (both GPUs)
| Component | Setting | Source |
|---|---|---|
| Channels | 4 channels (fragment + neutral-loss intensity and mass defect), n_bins 1200, nl_bins 600, + precursor/1000 | A, C (B: neutral) |
| FiLM conditions | adduct embedding, CE/100, CE-missing, polarity. **No instrument flag.** CE -> missing with p=0.15 in training | all; CE dropout A |
| Encoder | width 1536, depth 4, dropout 0.15, emb 256, gated pool; molecule tower unchanged | all |
| Augmentation (train only) | drop 15% of peaks; m/z jitter +-5 ppm; intensity x lognormal(0, 0.2); no noise-peak injection | all (noise peaks: B, C skip) |
| Negatives | 63 per anchor from the +-10 ppm window, **without replacement**: same-formula isomers first (up to 24), rest uniform from the window; small windows padded with a logit mask (no random fill); same-IK14 and **held-out validation keys excluded**; plus in-batch positives | A (isomer-first), B (mask), C (val keys) |
| Loss | InfoNCE (learned temperature, clamp 100) + 0.5 x fingerprint BCE | all |
| Data | enveda-180 keep 0.5 | A, C (B: 0.35) |
| Schedule | batch 256, 24 epochs, AdamW 5e-4, wd 1e-4, 5% warmup + cosine, fp16; 2 seeds per arm, ~20-30 min per seed, cap 45 min per seed | all |
| Score | first-stage score = cos + alpha * z(Bernoulli log-likelihood of fp_head), alpha in {0, 0.25, 0.5, 1} on the composite | B (A, C accept) |
| Arch 1 | not retrained in this run | A, C |

## The two arms (one per GPU, 2 seeds each)
- **GPU 0 = core.**
- **GPU 1 = core + training-only provenance bias** b[query_is_timsTOF, candidate_provenance], provenance in
  {enveda-180 tier A, tier B, other training structure, external}: 8 learned scalars added to every training logit,
  dropped at inference. (Merges A r1's 6-scalar table, C r2's arm and A r2's provenance one-hot; B's bits-MLP b(m) is
  left out because C's objection holds: it can absorb real NP-likeness and then throw it away.) The query flag appears
  only here, never in the encoder.

## Diagnostic cell (check 0, before the new models are used)
Load Arch 2 v1's checkpoint (attach the m1-casmi-v1 notebook output as an input) and re-score validation:
(i) as trained, (ii) with cond[:,2] = 0, (iii) with CE set to missing; and (iv) B's spectrum-free prior (each window
ranked by molecules(bits) against the mean validation query). Report balanced / NP-proxy (both halves) for each.

## Selection
- NP-proxy molecules split by a fixed hash: half S (selection) and half R (report).
- Composite = 0.5 x balanced + 0.5 x NP-proxy(S). Used for checkpoints, alpha, z-fusion weights of {arm 0, arm 1}
  on top of the team's fused first stage (grid {0, 0.5, 1, 1.5} each), and the reranker feature set.
- "+ member 1" reranker features kept only if reranked NP-proxy >= the best set without them and balanced drops
  <= 0.003.
- Every report quotes NP-proxy(R) with a bootstrap 95% CI.

## Go / no-go before spending a submission (all must pass)
1. Standalone NP-proxy(R) >= 0.55, CI excluding Arch 2 v1's value re-scored in the same run.
2. With the synthetic penalty applied, standalone NP-proxy gain over Arch 2 v1 >= 0.03.
3. Reranked NP-proxy >= best set without Member 1 features; balanced drop <= 0.003.
4. Pre-penalty tier-A share of test top-1 clearly below v1's 329/400 (relative to the window base rate).
5. >= 8 test molecules whose top-1 differs from the v1 submission.
If any fails: submit the pipeline without Member 1 reranker features, or don't submit.

## Out of scope for this run
Formula channels (B), bits-MLP bias expert (B), source-balanced negatives (C r1), isomer-only loss (folded into
isomer-first sampling), width 2048 / 30 epochs (v2 measures scale).

## Round 3 votes: A, B, C all ACCEPT WITH AMENDMENT. Amendments adopted (mutually compatible):
- (A1 + C1) Check 4 compares like with like: Arch 3's pre-penalty tier-A share of test top-1 vs Arch 2 v1's at the
  same first stage, both re-scored in this run on the same windows. Pass: Arch 3's share <= 0.8 x v1's, and its
  excess over the window tier-A base rate <= half of v1's excess.
- (A2) Checkpoint score_fn scores the first 600 validation molecules PLUS every NP-proxy(S) molecule and uses the
  composite.
- (B1) If check 0 (ii) (v1 with cond[:,2]=0) reaches NP-proxy(R) >= 0.55, flipped v1 becomes the baseline for
  checks 1-2; Arch 3 must beat it by >= 0.02 composite, otherwise submit flipped v1 instead.
- (B2 + C2) If the flag flip raises NP-proxy by < 0.05 (or NP-proxy(R) < 0.52), the instrument-flag diagnosis is
  "unconfirmed" in the write-up, check 2 must hold on both halves S and R, and arm 1 (provenance bias) is preferred
  when the two arms' composites are within noise.

## Round 4 (user lifted the MLP-only constraint): A, B, C all KEEP.
Reasons (shared): the measured fault is a conditioning shortcut, not the network family (flag-free M7 transformer,
M4 MLP and Arch 1 all sit at NP 0.63-0.65); a second peak transformer would correlate with M7's two fused seeds,
while the MLP's binned mass-defect / neutral-loss view is what fusion rewards (+0.011 even from broken v1); the LB
gap is candidate coverage, and stronger offline scorers have lost on the board (public FPNet); a transformer seed costs
~40 min vs ~25 and new code. FINAL: the MLP consensus above, with the round-3 amendments.
