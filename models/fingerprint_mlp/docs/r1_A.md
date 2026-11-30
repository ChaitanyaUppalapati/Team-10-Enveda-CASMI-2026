# Debater A (metric learning / retrieval) - Round 1: "De-confounded window-listwise dual encoder" (DWL-DE)

1. Summary. Keep Arch 2's FiLM residual-MLP dual encoder over the four channels, but (a) delete the instrument flag, (b) train against the full +-10 ppm candidate window listwise, (c) add a training-only bias that soaks up the timsTOF -> enveda-180 shortcut.

Diagnosis: Arch 2 v1 is the only team model that conditions on instrument (grepped M3/M4/M7 code) and the only one that collapses on NP-proxy: 0.408 (NP-proxy = the 250 enveda-np-examples, timsTOF) vs Arch 1 (same channels, no instrument flag) 0.630, M4's MLP dual encoder (meta = m/z, adduct, CE only) 0.650, M7 transformer 0.634. In training, timsTOF spectra are almost all enveda-180 synthetic chemistry, so FiLM on timsTOF=1 learns "this query is drug-like", and every test query is timsTOF. Supported by: 329/400 test top-1 tier-A synthetic before the penalty; adding M1 features to the reranker raised balanced 0.8754 -> 0.8779 but lowered NP-proxy 0.7345 -> 0.7248. On an NP-heavy board, v1's M1 features are likely neutral or negative.

2. Spec.
- Inputs: SpectrumFeatures(n_bins=1200, nl_bins=600) (fragment/NL intensity + mass defect = 3,600) + precursor/1000; 1000 -> 1200 because NP fragments extend past 1000 m/z.
- Training augmentation: per-peak dropout p=0.15, intensity-exponent jitter sqrt^U(0.8,1.2).
- Spectrum tower: Linear(3601 -> 2048) + GELU, 4 pre-norm residual blocks width 2048, dropout 0.15, LayerNorm. FiLM from adduct embedding (32), CE/100, CE-missing, polarity. NO instrument flag. Identity at init.
- Pool: existing gated pool over sampled sets (geometric, median 3, max 8) -> q_proj 256, L2.
- Molecule tower: 2048 bits -> 1024 -> 1024 -> 2048 -> m_proj 256. fp head 2048 -> 2048. ~55M params.
- Negatives: the positive's whole +-10 ppm pool window (val median 96), subsampled to 127 when larger; small windows padded with a logit mask (no random fill); same-InChIKey14 candidates masked; plus the batch's other 255 positives.
- Loss: CE over [in-batch | window] with learned temperature (init 1/0.07, clamp 100) + 0.3 x fp BCE. Training logit = s*cos + b[query_is_timsTOF, cand_tier], cand_tier in {tierA, tierB, other}: 6 learned scalars (product-of-experts bias, Clark et al. 2019), dropped at inference.
- Batch 256 molecules, enveda-180 keep 0.5, AdamW 5e-4, wd 1e-4, 5% warmup + cosine, 30 epochs, fp16.
- Checkpoint: 0.5 balanced (600) + 0.5 NP-proxy on a fixed 125-molecule half of the NP set; other 125 held out for reporting.
- 2 seeds, one per T4, ~40-50 min each (molecule-tower forwards dominate: ~0.6 TFLOP/step, ~645 steps/epoch).

3. Pipeline. Replaces Arch 2 v1/v2 as m2_clip (same interface, RetrieverEnsemble mean cosine, z-fused). Fusion weight chosen on 0.5 balanced + 0.5 NP-proxy; "+ member 1 MLPs" reranker features kept only if reranked NP-proxy does not drop. Arch 1 (weight 0) could be dropped to free GPU 0.

4. Why. Main bet: remove the shortcut that cost ~0.22 NP-proxy vs sibling MLPs (delete the flag, absorb the confound with b). 88.6% of loss is same-formula isomers, which fill the window: listwise softmax over the full window is exactly the test task, unlike 31 sampled negatives. The v1 curve was still rising at ep 15/16, so 30 epochs at width 2048 should add more.

5. Expected: balanced 0.77-0.79, NP-proxy 0.60-0.65 (~65% confident), isomer-heavy ~0.75; fused 0.835 -> ~0.840; reranked ~0.880 with NP 0.725 -> 0.74-0.75. LB +0.005 to +0.015 over v1; ~40% confident it beats noise (one answer = 0.004; the gap is mostly coverage).

6. Main risk: the synthetic penalty already removes most of the shortcut's damage on test, so NP gains measured without the penalty would not reach the LB. Checks: NP-proxy with tier-A demotion applied (as in val_what_if) for Arch 3 vs Arch 2 v1 - if the gap is < ~0.03, don't submit on this basis; tier-A share of Arch 3's test top-1 well below v1's; reranker ablation must not lose NP-proxy.

7. Concessions: NP-proxy is 250 molecules from one library -> noisy. Full window vs v2's 63 negatives is incremental. If the LB is limited by coverage, concede; then pivot this encoder (one dot product vs cached molecule embeddings) into the cheap scorer for generated one-step derivatives restricted to test windows.
