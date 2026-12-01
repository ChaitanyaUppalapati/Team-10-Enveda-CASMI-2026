# Debater B - Round 2

1. Critiques.
A: best-supported diagnosis; the select-on-125 / report-on-125 NP split is the right protocol.
- Accept: delete instrument flag from FiLM. Accept: 6-scalar (timsTOF x tier) training-only bias. Accept with change: full-window listwise negatives capped at 63 (127 only if v2 timing allows). Reject for this run: n_bins 1200/600 and width 2048 (scale; v2 already measures it). Accept: checkpoint 0.5 balanced + 0.5 NP-proxy on the 125/125 split.
C: right about the hygiene bug (no held-out val keys as negatives), label-free check (a) (tier-A share of test top-1 pre-penalty), NP-gated reranker sets. Source-balance thesis partly undercut by C's own concession (M7 same negative scheme, NP 0.634).
- Accept fix: no val keys as negatives. Accept augmentation (+-5 ppm, log-normal sigma 0.2, 10% peak dropout); skip noise-peak injection. Reject instrument-flag dropout p=0.3: remove the flag outright (constant on test, can only be a shortcut). Reject isomer-only InfoNCE as mostly redundant with listwise window. Defer source-balanced negatives unless check 0 implicates the molecule side.

2. Carrier: now rank A's instrument flag first, own molecule-tower prior second.
- M4's contrastive dual encoder (models/spectrum_formula/common/contrastive.py:23-49) has a learned bits tower and window hard negatives from a train+COCONUT pool (mostly NP-like) - worst case for an anti-NP prior - yet NP-proxy 0.659 (v1) / 0.650 (v2); its meta is m/z, adduct, CE only. So a learned tower with skewed negatives is not enough to cause the collapse.
- M7 transformer: same negative scheme and pool as Arch 2 (clip_e180_keep 0.5, clip_neg 31) -> 0.634. Arch 1: same four channels, no instrument -> 0.630.
- Unique to Arch 2: cond[:, 2] (timsTOF flag) in m1_models.py:225, into FiLM (:172-175). Flag on 62% train, 38% val, 100% test (member1.timsTOF_share); NP-proxy queries are timsTOF.
- Inference-only check 0 (no retraining): flag flip - re-score v1's val queries with cond[:,2]=0; if NP-proxy 0.408 -> ~0.6, flag is the carrier. Spectrum-free prior test: rank windows by molecules(bits) vs the mean query vector; if it places library answers well and NP answers poorly, the molecule side carries a prior too.

3. Joint design.
Core: Arch 2 encoder 1536x4, dropout 0.15, emb 256; FiLM on adduct, CE/100, CE-missing (NO instrument); C's augmentation as above; window-listwise negatives cap 63, logit-masked padding, same-IK14 masked, no val keys, + in-batch positives; CE with learned temperature (clamp 100) + 0.5 x fp BCE; training-only bias b[timsTOF, tier] (6 scalars); enveda-180 keep 0.35; batch 256, 24 epochs, AdamW 5e-4, wd 1e-4, 5% warmup + cosine. ~40-50 min/GPU.
Variants: GPU 0 = core. GPU 1 = core + bits-MLP bias expert b(m) (2048->256->1, dropped at inference) - tests whether the molecule side also carries a prior. Formula channels dropped from this run (too much code for one day).
Selection: per-variant checkpoint on 0.5 balanced + 0.5 NP (selection half); fusion grid {0,0.5,1,1.5} per variant, z-fused with team first stage, same criterion; "+ member 1" reranker features kept only if reranked NP (report half) >= 0.7345 and balanced drops <= 0.003.
Go/no-go: (1) standalone NP (report half) >= 0.58; (2) NP with synthetic penalty applied (val_what_if) > v1's 0.7424 by >= 0.01; (3) tier-A share of test top-1 pre-penalty clearly below v1's 329/400; (4) >= 8 test top-1 differ from the v1 submission, else the LB cannot move beyond noise - save the submission.

4. Deal-breakers: selecting models/fusion/reranker sets on balanced alone; keeping the instrument flag as an encoder input in any form; calling v2's scale-up the fix; submitting without check 0 (free, and otherwise we can't attribute a gain).
