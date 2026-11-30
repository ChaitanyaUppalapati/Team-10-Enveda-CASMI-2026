# Debate brief, round two: Member 1's Architecture 4 for Enveda CASMI 2026

Read first: the round-one brief `..\brief.md` (task, pipeline, team results, top public notebooks) and the round-one
consensus `..\consensus.md` (Architecture 3). This file adds what happened since and changes two constraints.

## Constraints that changed
- **Not MLP-only any more.** The project owner lifted that constraint. Any architecture is allowed, but it must run
  offline on Kaggle 2x T4 inside the existing pipeline and must not duplicate a teammate's model outright (Member 7's
  contrastive peak transformer and Member 3's ResidualMLP are already in the pipeline).
- **Compute:** the v3 notebook ran 184 min of the 9 h limit; Member 1 training was 37 min per T4 (2 seeds x 18.5 min).
  You may plan up to about 2.5 h of training per T4. Weekly GPU budget left: roughly 25 h (each full run uses about
  3-6 h). Submissions: 5 per day for the team. Final deadline 2026-12-14.
- Still no external spectral libraries, no third-party datasets or pretrained weights.

## What Architecture 3 (m1 v3) did
Arch 2 without the timsTOF FiLM flag; isomer-first window negatives (63, 24 isomers) with held-out validation
structures banned; augmentation (15% peak drop, +-5 ppm, lognormal 0.2 intensity); CE dropout 0.15; InfoNCE + 0.5
BCE; 1200/600 bins, 1536x4, 24 epochs, 2 seeds per arm; arm 2 = + training-only provenance bias. All choices made on
composite = 0.5 x balanced + 0.5 x NP-proxy(S). Full run summary: `..\..\results\m1_v3_summary.json`.

| model (validation, MRR@25) | balanced | class 1 | class 2 | NP-proxy | isomer-heavy |
|---|---|---|---|---|---|
| m3_core (Arch 3, 2 seeds) | **0.828** | 0.868 | 0.787 | **0.686** | 0.810 |
| m3_bias (provenance-bias arm) | 0.789 | 0.807 | 0.772 | 0.572 | 0.768 |
| M7 contrastive transformer (clip) | 0.797 | 0.831 | 0.763 | 0.646 | 0.773 |
| M3 ResidualMLP heads (mean_tuned / attention) | 0.727 / 0.724 | | | 0.628 / 0.651 | |
| Arch 2 v1 as trained / flag off / CE hidden | 0.741 / 0.719 / 0.727 | | | 0.431 / 0.607 / 0.454 | |
| team first stage (fused, no Member 1) | 0.822 | | | 0.683 | |
| fused with m3_core (weight 1.5) | 0.855 | 0.884 | 0.826 | 0.729 | 0.842 |
| reranked ("+ member 1 MLPs" set) | 0.886 | 0.891 | 0.880 | 0.744 | 0.876 |
| reranked + synthetic penalty (what was submitted) | 0.552 | 0.802 | 0.303 | **0.754** | 0.508 |

- Reranker ablation (balanced / NP): first stage only 0.848 / 0.697; + library 0.881 / 0.720; + contrastive
  transformer 0.882 / 0.734; + member 1 0.890 / 0.738. Top feature by gain: `m3_core_sim_gap` (188k), next `clip_gap`
  (62k), `first_rank` (56k).
- Loss after reranking: 88.4% beaten by a same-formula isomer, 7.1% by a different formula, 4.5% not in the line-up.
- The provenance-bias arm trained to lower InfoNCE (0.47 vs 0.56) but generalised worse: the bias table it learned
  is large (about +-2.4), so the encoder offloaded the provenance shortcut onto it only partly.
- Validation training curve (m3_core, seed 1): 0.38 (ep 1), 0.63 (7), 0.71 (13), 0.73 (20-24): still creeping up.

**Public leaderboard 0.316.** v10 (team pipeline without Member 1) 0.343, m1 v1 0.302. So v3 beat v10 on every
validation slice, including NP-proxy reranked (0.744 vs ~0.735) and NP-proxy with the penalty (0.754), and still lost
on the board by 0.027 (about 3-4 public molecules moving from rank 1 to rank 2-3; the public board is ~125 molecules,
so the noise on a single comparison is large, but three submissions now point the same way: adding Member 1's
model has lowered the board twice).

## The failed check (gate 4) and test-side facts
- Test top-1 **before** the synthetic penalty: an enveda-180 tier-A structure for 92.8% of test molecules with
  m3_core alone (v1 Arch 2: 89.0%); tier-A share of the test candidate windows (base rate): 52.6%. After reranking,
  test top-1 was tier A for 328 of 400 and tier B for 6; the penalty changed top-1 for 326 of 400. Tier A covers 38.6%
  of all test top-25 slots, tier B 5.1%.
- Data provenance: 182,941 enveda-180 structures; tier A (enveda-180 and not natural) 182,897; tier B (other training
  structure, not natural) 80,794. Validation answers in tier A: 37.5%, in tier B: 44.1%. NP-proxy answers: 0 in A,
  0 in B, 100% in the external pool (96.4% in PubChemLite, 3.6% in COCONUT). Validation answers in the external pool:
  40.9%.
- Training spectra: 62% timsTOF (essentially all enveda-180), CE known 90%. Validation: 38% timsTOF. Test: 100%
  timsTOF, CE known 100%.
- NP-proxy (query_lib == "enveda-np-examples") is only 250 validation molecules (halves S 134 / R 116); its 95% CI is
  about +-0.06. It is the only labelled slice that resembles test (natural products, answer outside the training
  structures), and it did not predict the board ordering between v10 and v3.

So on test the model's first choice is almost always a synthetic enveda-180 structure, which the penalty then
removes; the submitted ranking is decided by how the models order the **remaining** candidates (COCONUT,
PubChemLite, other training structures) for a timsTOF natural-product spectrum. Training data has very few examples
of exactly that situation: enveda-180 queries teach "timsTOF-looking spectrum -> enveda-180-looking structure", and
non-timsTOF library queries teach ranking among natural candidates on other instruments.

## The question for this round
Agree on **one architecture (Arch 4)** for Member 1's next run that is most likely to beat **0.343** on the public
board, not just validation. Address explicitly:
1. Why v3 lost on the board despite higher validation (including NP-proxy). Which explanation does the data favour,
   and which cheap check in the next run would confirm or refute it?
2. What the model should be trained and selected on so that it improves the post-penalty ranking on timsTOF natural
   products (e.g. what to do with enveda-180 queries and tier-A candidates in training, domain-invariance methods,
   label-free test-side checks such as the tier-A share or agreement with v10's submission, test-time adaptation).
3. How it enters the pipeline (first stage, reranker features, or both) without repeating v1/v3's pattern: Member 1's
   features dominating the reranker (`m3_core_sim_gap` 3x the next feature) and raising validation but not the board.
4. Concrete hyperparameters, expected effect, the risk it guards against, and go/no-go gates that the next run can
   evaluate before a submission is spent. Every gate must be computable inside the notebook.

Code you can read (read-only; do not edit files, do not run Kaggle or git commands):
`..\..\common\m1_models.py`, `..\..\notebooks\m3_cells.py`, `..\..\notebooks\build_m1_notebook.py`,
`..\..\README.md`, `..\..\results\m1_v1_summary.json`, `..\..\results\m1_v3_summary.json`, the round-one debate files
in `..\`, and teammates' entries in `C:\Users\chait\OneDrive\Documents\GEN AI Project\experiments\entries\`.
