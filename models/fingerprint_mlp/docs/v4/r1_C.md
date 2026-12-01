# Round 1, debater C (distribution shift, skeptic): Arch 4 "stratum-matched retriever, selected post-penalty"

## 1. Why v3 lost on the board
- **No contradiction to explain.**
  - On NP-proxy, v3's edge over v10 was +0.009 reranked (0.744 vs ~0.735). The paired SE on 250 molecules is about
    0.014, so that is 0.6 SE. Member 1's reranker features added +0.004 NP.
  - The board gap (-0.027) is about 1.5-2 SE (~40 public top-1 changes, ~30% of them with a nonzero rr difference of
    ~0.6: SE ~0.012-0.017).
  - Both fit a true effect of about 0 to -0.01. A single board gap is not separable from noise, and v1 and v3 are
    correlated, so they are not two votes.
- **The validation gains sit in a stratum the penalty discards.** Validation answers are 37.5% tier A and 44.1% tier B,
  and the penalty sends class 2 from 0.880 to 0.303. Yet 0.5 x balanced chose the checkpoints, alpha, the fusion weight
  1.5 and the reranker set. That rewards recognising synthetic answers, which is worth nothing on test.
- **Gate 4 measured the shortcut in the wrong place.** Tier-A top-1 is 92.8% against a 52.6% base rate, but that is the
  pre-penalty top-1, which is never submitted. The penalty changed 326/400 test top-1s but moved NP-proxy only +0.010,
  so test mostly runs a "residual ordering" regime that NP-proxy barely exercises.
- **Refuting checks:**
  - (a) Paired bootstrap of (team + Member 1) minus team-only, reranked and penalised, on NP-proxy and on N-lib (§2).
    A lower bound >= +0.02 refutes "zero effect".
  - (b) Regime ratio = (share of test molecules whose post-penalty top-1 changes when Member 1 is added) / (the same on
    NP-proxy). A ratio >= 2 favours shift over noise.

## 2. Training and selection
- **Stratum-matched negatives.** Stratum = synthetic (PROV <= 1, tiers A/B) or natural (PROV 2/3).
  - Window negatives and in-batch logits come only from the anchor's own stratum.
  - Provenance then carries no information inside any softmax, so the shortcut is not identifiable. The v3 bias table
    modelled it and lost (NP 0.572); this removes it.
  - It trains exactly what the penalty leaves on test: natural against natural.
  - Code: `window_negatives(..., stratum=S)` masks `S[idx] != S[pos]`. Draw 2 x n_neg and keep the first 63 valid, with
    isomer-first inside the stratum. `info_nce_masked` gets `inb_valid`.
- **Everything else = Arch 3 core:** 1200/600 bins, 1536x4, dropout 0.15, emb 256, flag-free FiLM, CE drop 0.15,
  augmentation, InfoNCE + 0.5 BCE, e180 keep 0.5, banned validation keys. Only one change, so the ablation stays
  readable.
- **Schedule:** 30 epochs (curve still rising), batch 256, AdamW 5e-4, cosine, 3 seeds per GPU at ~23 min each, so
  ~70 min per T4 (cap 35 min per seed).
  - GPU 0 = Arch 4.
  - GPU 1 = control: Arch 3 core, same seeds and schedule, as a clean paired ablation.
  - Three seeds also cut variance and feed gate 5.
- **Selection metric, composite4** = 0.5 x NP(S)_pen + 0.5 x N-lib_pen:
  - N-lib = validation molecules with a natural answer, outside NP-proxy, about 290.
  - "_pen" means scored after `demote_syn`.
  - Balanced is reported only.
- **One-SE rule:** for checkpoints, alpha, fusion weight and reranker set, take the choice with the least Member 1
  influence whose composite4 is within one paired-bootstrap SE of the best. On ~420 selection molecules the argmax of a
  16-cell grid fits noise.
- **Not in this run:**
  - DANN: instrument is confounded with the label, and invariance under label shift hurts (Zhao et al. 2019).
  - Importance weighting: there are no timsTOF natural training queries, so support is near-disjoint and the weights
    explode.
  - Test-time adaptation: there is too little labelled target data to validate it.

## 3. Pipeline entry
- **First stage:** Member 1's z-scores are computed over natural candidates only; synthetic candidates get 0 and the
  penalty handles them.
- **Reranker:** Member 1's features are NaN for synthetic candidates. The gap is measured to the best natural candidate.
  Only rank-in-lineup and gap are used, for sim and ll (4 features), so the model cannot encode tier A or dominate.
- **Default is v10** (weight 0, no features); Member 1 must earn its way in.

## 4. Gates (in-notebook; any failure means submitting the same run's team-only pipeline)
1. **Labelled:** reranked and penalised, team + Arch 4 minus team-only gains >= +0.01 NP on both S and R, and the paired
   lower bound on NP + N-lib is > -0.005.
2. **Ablation:** Arch 4 NP_pen >= control_pen + 0.02 (paired). If not, the control may enter only by passing gates 1
   and 3-5.
3. **Regime match (label-free):** regime ratio <= 2.
4. **Trust region (label-free):** 8-60 of 400 post-penalty top-1 changes against team-only, with >= 70% of the new
   top-1s inside team-only's top 5. The expected board delta, (changes / 400) x mean rr gain per changed NP-proxy
   molecule, must have a 90% lower bound > 0.
5. **Disagreement (label-free, Jiang et al. 2022):** Arch 4's seed-pair post-penalty top-1 disagreement on test is <=
   that of M7's two clip seeds and of the control. Missing-answer windows affect all of them equally.

- Old gate 4 (tier-A top-1 share) is retired as pre-penalty and undefined across strata; it is still reported.

## Expected effect and main risk
- **Expected:** standalone NP_pen +0.02-0.04 over control. Board 0.345-0.36 if the gates pass; otherwise a fallback to
  v10's 0.343 instead of a third loss.
- **Guards against:** selecting on synthetic-answer skill, the shortcut leaking into the residual ordering, and chasing
  noise.
- **Main risk:** the natural stratum has no timsTOF training queries, so the natural-product instrument shift is
  untouched, and natural windows are smaller (fewer negatives). NP could then drop, which gate 2 catches.
