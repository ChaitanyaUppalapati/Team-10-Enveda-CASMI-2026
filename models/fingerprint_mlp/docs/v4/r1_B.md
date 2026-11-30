# Debater B, debate 2 round 1: Arch 4 "provenance-blocked, timsTOF-restyled retriever, penalty-first"

## 1. Why v3 lost
- **Noise is about 1 SE.** 0.027 is 3-4 of ~125 molecules. NP-proxy v3 vs v10 was +0.01 to +0.02 (CI +-0.06), so it never said v3 > v10. The
  three submissions together give about 1.5-2 SE: suggestive, not proven.
- **Favoured: the line-up features shift once tier A is removed.** `lineup_features` sets `_gap = s - max(line-up)` (and `_iso_gap` is relative
  to the best same-formula candidate).
  - On test, the line-up maximum is tier A for 92.8% of molecules. The penalty deletes it, so every candidate still eligible sits at a negative gap.
    That is the region where the reranker learned "not the answer" from its top feature (`m3_core_sim_gap`, 3x the next).
  - NP-proxy cannot show this: the penalty moved NP-proxy by only +0.010, while test top-1 changed for 326 of 400. So NP-proxy line-ups are
    rarely led by tier A. **NP-proxy is test-like in its spectra, not in its line-ups.**
- **Second carrier: a provenance shortcut carried by the spectrum style.** The bias table gives timsTOF queries tier A +2.48 and external -2.65
  (about 5 nats). v3 is flag-free and still picks tier A for 92.8% of test top-1 (v1: 89%). In training, timsTOF means enveda-180, so instrument
  and chemotype are confounded and no invariance loss can separate them. The confound must be broken in the data.
- **Checks (inference only, v3 `arch3_m3_core.pt` attached):**
  (a) tier-A top-1 share and window base rate, NP-proxy vs test;
  (b) a **test-regime slice**: validation molecules with a non-tier-A answer (~1,800, includes all NP-proxy), with tier A removed before the
  line-up. Rerank it with and without M1 features, standard vs penalty-first;
  (c) label-free: median `m3_core_sim_gap` of the post-penalty test top-1 vs the same on slice (b).
  **Refuted if** NP-proxy's tier-A share is at or above 0.8 (like test), or if on (b) the M1 features do not lose under the standard pipeline.
  What would then remain is noise or style bias among non-tier-A candidates (G4).

## 2. Training and selection
- **Base:** Arch 3 core unchanged (1200/600 bins, 4 channels, FiLM adduct/CE/CE-missing/polarity, 1536x4, InfoNCE + 0.5 BCE, augmentation,
  CE dropout 0.15, validation keys banned, e180 keep 0.5). The bias arm is dropped.
- **Provenance-blocked contrast** (about 25 lines in `train_retriever`/`window_negatives`):
  - G_A = anchors whose positive is tier A; G_N = all other anchors.
  - Batches are single-group, so in-batch negatives never cross groups.
  - Window negatives: tier A only for G_A, non-tier-A only for G_N (isomer-first within that set, masked padding).
  - No gradient ever compares tier A with non-tier-A for one query, so the shortcut gets zero gradient. Enveda-180 still teaches timsTOF
    fragmentation through within-library isomers.
- **Target-matched timsTOF restyling** (`restyle_peaks` next to `augment_peaks`):
  - Why: test spectra are PASEF from NP extracts, with wider isolation, chimeric co-isolated fragments, a noisier low-mass region and about 10 ppm
    accuracy. G_N spectra are mostly clean Orbitrap/QTOF standards.
  - What, with p = 0.5 per G_N spectrum: add k ~ Poisson(lambda) peaks borrowed from another batch spectrum at x U(0.02, 0.15) intensity (some
    above the precursor); intensity power gamma; +-8 ppm jitter; CE resampled from the test CE distribution.
  - How lambda in {0, 3, 6, 10} and gamma in {0.8, 1, 1.2} are chosen, **label-free**: minimise the mean |standardised difference| to **test**
    spectra on 6 statistics (peak count, TIC fraction below m/z 150, fraction of peaks above the precursor, precursor-peak intensity, intensity
    entropy, base-peak m/z / precursor).
- **Schedule:** the curve is still rising at epoch 24, so 32 epochs (~25 min/seed), **3 seeds per arm**. Otherwise AdamW 5e-4, warmup + cosine,
  batch 256. About 80 min per T4.
- **Arms:** GPU 0 = blocked + restyled; GPU 1 = blocked only. Within 0.01 composite, take blocked only.
- **Selection** (checkpoints, alpha, fusion, reranker set): composite = 0.5 x slice (b) MRR + 0.5 x NP-proxy(S), both penalty-first. Slice (b) is
  about 7x NP-proxy, so noise is lower. Balanced MRR is reported only.

## 3. Pipeline entry
- **Penalty-first, for the arms and the no-M1 baseline alike:**
  - test: remove tier A from the windows *before* z-fusion, top-100 line-ups and features (tier-B demotion as in v10);
  - reranker: train only on validation molecules with a non-tier-A answer, with tier A removed from their line-ups.
  - `_gap` then means "gap to a candidate that could be the answer" in training and test alike.
- First stage: z-fusion weight in {0, 0.5, 1, 1.5} on the composite.
- Reranker: M1 `_sim`/`_ll` features only through G3, with their gain share reported.
- Write both `submission.csv` and `submission_noM1_penaltyfirst.csv`, so the pipeline fix and the model can be told apart.

## 4. Go/no-go gates (all computed in the notebook)
- **G1:** pre-removal tier-A share of test top-1 at most base rate + 0.10 (about 0.63; v3 0.928).
- **G2:** slice (b) MRR at least v3 m3_core - 0.005 (re-scored penalty-first in the same run), and NP-proxy(R) at least v3 - 0.02.
- **G3:** "+ M1" on slice (b) at least the best set without M1 + 0.005; NP(S) down by at most 0.01; M1 at most 50% of LightGBM gain. Otherwise
  no M1 reranker features.
- **G4 (v10 output attached):** test top-1 differs from v10 on 8 to 120 molecules, and the COCONUT/training-natural share among the changed
  ones is at least v10's.
- **G5:** restyling halves the 6-statistic distance to test; otherwise use the GPU-1 arm.

## Effect and risk
- Expected: penalty-first about +0.00 to +0.02; the model +-0.02. P(> 0.343) about 40%, given 1 SE is about 0.02.
- Main risk: a wrong noise model in restyling costs NP-proxy (guarded by G2, G5 and the GPU-1 arm). Blocking loses tier-A vs external
  discrimination for timsTOF queries, which is harmless as long as the penalty's assumption (no tier-A answers on test) holds.
- Guards against: a reranker reading a feature whose test distribution never occurs in training.
