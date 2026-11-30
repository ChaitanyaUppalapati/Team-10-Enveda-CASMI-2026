# Round 2: Debaters A (metric learning) and C (generalisation skeptic), condensed

## A, round 2
- **On B:** right that the selection rule needs NP-proxy and that BCE representations transfer to NP (Arch 1 0.630).
  Wrong that the molecule tower is the culprit: M7's transformer and M4's dual encoder both have learned Morgan
  towers and keep NP 0.634 / 0.65.
  - Bias expert: accepted, but with bits plus a provenance one-hot.
  - BCE 0.5 and cos + alpha * z(loglik): accepted.
  - Formula channels: rejected for this sprint.
  - Augmentation and the spectrum-free check: accepted.
- **On C:** right about test-like selection, the label-free tier-A check, and the hygiene bug (`sample_negatives`
  can draw held-out validation keys). C undercuts its own carrier: M7 uses the same negatives and keep 0.5.
  - Source-balanced negatives: an ablation arm.
  - Isomer-only loss: folded into isomer-first sampling.
  - CE dropout 0.15: accepted. Instrument flag: removed outright.
  - Keep 0.25: rejected (enveda-180 is the only large timsTOF source).
  - Selection on all NP-proxy: rejected (split selection/report).
- **A gives up** the full-window listwise loss: v2 tests 63 negatives, and isomer-first gets most of the benefit.
- **Carrier:** the instrument flag, with CE as accomplice.
  - Models without instrument conditioning sit at NP 0.63-0.65 (M7 `validation.clip` 0.6337, M4 meta = m/z, adduct,
    CE in `spectrum_formula/common/features.py:91`, Arch 1 0.6299). Arch 2 alone conditions on instrument and gets
    0.408.
  - Training timsTOF is about 99.9% enveda-180.
  - Decisive check: re-score v1 with `cond[:,2]=0`.
- **Joint design (A's version):** 1200/600 bins, flag-free FiLM, CE dropout 0.15, 1536x4, augmentation, 63
  negatives (24 isomers + 39 window, validation keys masked), InfoNCE + 0.5 BCE, keep 0.5, 24 epochs, 2 seeds per GPU.
  Arms: core + bits/provenance bias expert | core + provenance-balanced negatives.

## C, round 2
- **Bottom line:** the evidence points to A's carrier. C's own provenance theory and B's molecule-tower theory are
  weakened by teammates' models that share those components and keep NP 0.63-0.65.
- **On A:**
  - Accepted: delete the flag, 1200/600 bins, full-window loss (subsumes isomer-only InfoNCE), the 6-scalar tier
    bias, and the 125/125 split.
  - Rejected: 2048x4 / 30 epochs. The v1 curve was flat (0.747 -> 0.746), and M4's wider v2 gained +0.008 balanced
    but lost 0.009 NP.
- **On B:**
  - Accepted: cos + alpha * z(fp loglik), BCE at 0.5, and the spectrum-free check.
  - Rejected: the bits-only b(m), which can learn real NP-likeness and then discard it; the formula channels (no time
    in a day); and the library-structure negatives (the M4 evidence).
- **Own round 1:** dropped source-balanced negatives. Kept augmentation, composite selection, validation keys
  excluded from negatives, and dropping Arch 1.
- **Joint design (C's version):** the core on both GPUs, with arm 1 = core + 6-scalar training-only tier bias.
  - Report on NP half B only.
  - Gates: NP(R) >= 0.58 with a CI excluding 0.408; NP gain with the penalty >= 0.03; tier-A top-1 share below v1;
    reranked NP >= 0.7345.
