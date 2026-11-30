# Debater B (MS/MS domain) - Round 1: "Arch 3 = debiased, formula-aware conditioned retriever (A2-DB)"

1. Summary. Keep Arch 2's FiLM-MLP + gated pool, but (a) remove the structure prior the contrastive molecule tower learns (which is what fails on natural products) and (b) give the encoder exact fragment/neutral-loss formulas as hashed channels.

Diagnosis that drives everything: Arch 2 = 0.752 balanced but only 0.408 NP-proxy, while Arch 1 (BCE, no molecule tower) keeps 0.630 and ResidualMLP 0.661. Same spectrum features, 0.22 NP gap -> the culprit is the learned molecule tower, not the spectrum encoder. Training positives are always competition-library structures (66% enveda-180, kept 0.5); window negatives are mostly COCONUT/PubChemLite. So mol(bits) can learn "library-like = positive, NP/PubChem-like = negative", exactly inverted for test. The reranker ablation already shows the cost: "+ member 1 MLPs" moved balanced 0.8754->0.8779 but NP-proxy 0.7345->0.7248, and was chosen on balanced. v1 probably costs LB.

2. Spec.
- Inputs: Arch 2's 4 channels (1000 frag + 500 loss bins, intensities + mass defects), CE/instrument/mode FiLM, adduct embedding.
- New: fragment-formula channel (2,048 hashed bins, sqrt-intensity) + loss-formula channel (1,024 hashed bins). Formula per peak = lowest-ppm subformula (10 ppm) of the union of distinct formulas in the query's own +-10 ppm candidate window (same rule train/test, no true-formula leak); unmatched -> "none" bin. Precomputed CHNOPS table <=700 Da, RDBE>=-0.5, searchsorted; ~10 min CPU, overlapping GPU-0 training.
- Encoder: stem 6,073 -> 1536, 3 FiLM residual blocks (width 1536, dropout 0.15), gated pool. Augmentation: 10% peak dropout, +-3 ppm m/z jitter, log-normal intensity jitter sigma 0.2.
- Heads: q/m projections 256-d; fp_head 1536->2048. New bias-only expert b(m): MLP 2048->256->1 on candidate bits alone.
- Loss: InfoNCE on logits tau*cos(q,m) + b(m) (product-of-experts debiasing, Clark et al. 2019); b(m) dropped at inference. BCE weight 0.3 -> 1.0 (BCE is what transfers to NP).
- Negatives (63/anchor): 32 from same +-10 ppm window structures that are themselves training-set molecules (same-formula first) - makes "is a library structure" non-discriminative; 31 external window structures. Fallback each way.
- Batch 256, 24 epochs, AdamW 5e-4, wd 1e-4, 5% warmup + cosine. Checkpoint criterion: 0.5 balanced + 0.5 NP-proxy MRR (not balanced alone).
- ~35M params (v1 30.2M), ~20-25 min/seed on one T4; two seeds in parallel.

3. Pipeline. Replaces Arch 2 v1 everywhere. First stage: cos + alpha*z(Bernoulli loglik from fp_head) (alpha tuned on val), z-fused with team "fused", fusion weight chosen on 0.5 balanced + 0.5 NP-proxy. Reranker: m2_sim_* plus new m3_ll_* line-up/iso-gap features; reranker feature-set selection uses the same mixed criterion so a set that drops NP-proxy is never picked again. Arch 1 stays at weight 0.

4. Why. Test is NP/timsTOF; NP-proxy is our closest slice. Removing a prior that penalises NP-like candidates should close much of 0.408-vs-0.63. Exact fragment formulas carry what 1-Da bins + averaged defect lose (C9H7O3+ vs C10H11O2+ at same nominal mass); MIST/CSI:FingerID gain from formula annotation; timsTOF ~5 ppm suffices for formulas <~300 Da. 88.6% of loss is same-formula isomers: fragment formulas (not precursor) separate scaffolds.

5. Expected (moderate confidence on val, low on LB): standalone balanced 0.74-0.77, NP-proxy 0.408 -> 0.58-0.65, isomer-heavy +0.01-0.02; fused NP +0.02; reranked NP +0.01-0.02 with balanced +-0.003. LB +0.005 to +0.015 vs v1 (much of it removing v1's likely negative effect). ~55% on a move above the ~0.005 noise.

6. Main risk: the NP gap is spectral domain shift, not a structure prior; then debiasing does nothing and costs balanced. Cheap check on v1 before training: spectrum-free score (v1 molecule tower vs the mean validation query vector) per window; if that prior alone ranks library answers well and NP-proxy answers poorly, the shortcut is confirmed. After training: b(m) absorbs it, cos-only spectrum-free MRR collapses, NP-proxy rises beyond a bootstrap CI (small slice). Submit only if reranked NP-proxy rises and balanced drops <=0.003.

7. Concessions: if the spectrum-free check shows no prior, the debiasing argument falls (back pure-BCE/FiLM or another's idea). Formula channels are the most expendable - drop first if time is short. A first-stage MLP cannot fix answers missing from the pool; candidate coverage is where larger LB gains are.
