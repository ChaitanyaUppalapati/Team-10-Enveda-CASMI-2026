# Debater C (generalisation skeptic) - Round 1: Provenance-Balanced, timsTOF-Robust Conditioned Retriever ("Arch 2-PB")

1. Summary. Keep the Arch 2 FiLM-MLP retriever but retrain it so it cannot win by recognising library provenance, add timsTOF-style augmentation and an isomer-only loss, and select checkpoints/fusion on test-like slices.

Why the gap is a shortcut, not capacity:
- Every validation answer is a competition structure (build_pool includes all of meta, held-out val structures included); external structures are ~75% of the pool (821,960/1,097,770).
- Arch 2's positives are always training-library structures (~50% enveda-180 after keep 0.5); sample_negatives draws window negatives uniformly, so they are mostly COCONUT/PubChemLite. The molecule tower can learn "looks like the training library" = positive.
- Symptoms: 329/400 test top-1 were tier-A enveda-180 before the synthetic penalty; Arch 2 NP-proxy 0.408 vs transformer 0.634, ResidualMLP 0.661; the v1 "+ member 1 MLPs" reranker set raised balanced 0.8754->0.8779 but cut NP-proxy 0.7345->0.7248 - a validation-only gain chosen because selection was on balanced.
- Teammates' runs: NP-proxy tracks LB better than balanced (M8 recall priors: balanced 0.499, NP 0.734, LB 0.224; M8 late fusion: balanced 0.687, NP 0.579, LB 0.200). Same lesson as the public FPNet result.
- Hygiene bug: held-out validation structures can be sampled as negatives.

2. Spec.
- Inputs: same 4 channels (frag/NL intensity + mass defect, 1000/500 bins), precursor/1000.
- Training-only timsTOF augmentation: m/z jitter +-5 ppm, log-normal intensity noise sigma 0.2, drop 10-30% of peaks <5% relative intensity, add 0-3 noise peaks.
- Conditioning: FiLM on adduct, CE, timsTOF, mode; condition dropout: instrument flag p=0.3, CE -> "missing" p=0.15 (test is 100% timsTOF; the flag should not carry library identity).
- Backbone: width 1536, depth 4, dropout 0.15, emb 256; gated pool and molecule tower unchanged. ~35M params.
- Negatives (63/anchor): 16 same-formula isomers from the window; 47 window negatives drawn with source-balanced weights so the source mix (enveda-180 / other train / COCONUT / PubChemLite) of negatives matches positives' (half provenance-matched, half uniform); never a held-out validation key; plus in-batch.
- Loss: InfoNCE + 0.5 x isomer-only InfoNCE (positive vs its 16 isomers) + 0.3 x fp BCE.
- Data weighting: enveda-180 keep 0.25 (was 0.5); train molecules also in COCONUT drawn 2x/epoch; timsTOF spectra oversampled 2x in sets.
- Batch 256, 24 epochs, LR 5e-4, 5% warmup + cosine. Checkpoint: 0.5 balanced + 0.5 NP-proxy on ALL NP-proxy molecules (not the first 600).
- ~20-25 min/seed; 3 seeds; drop Arch 1 (fusion weight 0) to free GPU 0.

3. Pipeline. Replaces Arch 2 v1 under the same names (m2_clip, m2_sim_*). Fusion weight chosen on the composite. The member-1 reranker set is used only if reranked NP-proxy >= the "+ contrastive transformer" value (0.7345).

4. Why. Removes a provenance prior that helps val (answers always competition structures) and hurts test (answers often external NPs). Isomer-only term targets the 88.6% isomer loss. Augmentation + condition dropout target the 62% (train) / 38% (val) -> 100% (test) timsTOF shift. The v2 scale-up alone (2048x4, 30 epochs) is not expected to transfer (curve plateaued at 0.747; FPNet lesson).

5. Expected (low-moderate confidence): standalone balanced 0.74-0.76, NP-proxy 0.408 -> 0.55-0.62, isomer-heavy 0.73-0.75; fused NP-proxy 0.686 -> ~0.70; reranked balanced ~0.877, NP-proxy 0.725 -> 0.735-0.745. LB +0.005 to +0.015 vs v1; ~40% chance of clearing +-0.005 noise.

6. Main risk: source balancing removes real chemistry signal, and NP-proxy (~250 molecules, SE ~0.025) is too noisy to confirm. Checks before a submission (mostly label-free): (a) share of test top-1 (pre-synthetic-penalty) that are tier-A/training-library structures vs their base rate in test windows - v1 329/400, must fall toward base rate; (b) val MRR gap between answers in vs not in the external pool should shrink; (c) standalone NP-proxy >= 0.55; (d) fused NP >= 0.686 and reranked >= 0.7345 with bootstrap CIs. If (a) does not move, do not submit.

7. Concessions: least sure the source mix is the main cause - M7's transformer uses the same negative scheme and still gets 0.634 NP; spectrum-side features or the FiLM instrument shortcut may matter more, so would accept ablating balanced negatives vs augmentation alone. The largest test losses are probably answers missing from the line-up (weak group), which no first-stage MLP fixes; any Member 1 model is probably capped at ~+0.01-0.02 LB.
