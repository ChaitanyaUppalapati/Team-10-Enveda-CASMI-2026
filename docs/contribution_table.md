# Contribution table

**Owner:** Member 1. Built from the team schedule, the merged pull requests and `experiments/entries/` as of
2026-11-30. Public LB is the Kaggle public leaderboard (MRR@25, about 30% of test). Each member should check their own
row and send corrections by PR.

## Members, roles and work

| Member | GitHub | Role | Main work (PRs) | Architectures | Best public LB |
|---|---|---|---|---|---|
| 1 | @ChaitanyaUppalapati | Repo and integration lead; fingerprints; MLP models | Repo scaffold, CI, CODEOWNERS and the shared contracts (`src/casmi/interfaces.py`, `configs/`); experiment-log tooling (`experiments/build_log.py`) (#1, #15). Morgan fingerprint targets (`src/casmi/fingerprints/morgan.py`). Four MLP retrievers inside Member 7's pipeline, each chosen by a three-expert design debate (#18) | Arch 1 fingerprint MLP; Arch 2 FiLM-conditioned contrastive MLP (adduct, CE); Arch 3 flag-free debiased retriever; Arch 4 stratum-blocked, penalty-first retriever | 0.316 (m1 v3) |
| 2 | @Ashley96yy | Data loading, EDA, preprocessing | Shared parquet readers with schema checks and query maps; preprocessing (binning, square root, optional filtering and deisotoping); five cleaned notebooks (#2) | Arch 1 1D CNN; Arch 2 multi-resolution CNN (training and candidate-scoring modules, smoke-tested) | — |
| 3 | @nithyaanantharamanGIT | Baselines and spectrum encoders; the team validation protocol | B1 mass-only and B2 library-search baselines (#5); the `casmi-split-v1` validation split, pool and evaluation helpers that every later model reports on (#6) | Arch 1 residual MLP fingerprint predictor; Arch 2 peak-set transformer | 0.146 (B2) |
| 4 | @ArpanaSinghSJSU | Candidate databases; spectrum + formula models | COCONUT candidate pool, structure standardisation, adduct-aware mass lookup and coverage audit (#9); PubChem candidate channel, shortlist tables, mixed-size ensemble and tests (#11, #17) | Arch 1 dual-branch spectrum + formula network; Arch 2 contrastive spectrum–molecule model (val 0.816) | 0.217 (dual-branch v4) |
| 5 | @SrilakshmiNarayanaMurthy | Evaluation and rerankers | Shared MRR@25 scorer with tests (#12); B3: COCONUT candidates + fingerprint scores + LightGBM LambdaRank reranker, with validation results (#16) | B3 integrated reranker | — |
| 6 | @zohebwaghu | Submission, offline notebook, runtime | Self-contained `solo/` pipeline from raw spectra to `submission.csv` (PubChem candidates, LambdaRank reranker, offline notebook) (#13); offline runtime report and stage timings (`docs/runtime_report.md`) | Solo end-to-end pipeline | 0.243 (solo v1) |
| 7 | @rahulmohannett | Pooling models; competition summary; report | Competition summary (#3); spectra pooling prototype, mean vs DeepSets vs attention (#4); offline Kaggle notebooks v1–v10: COCONUT + PubChemLite pool, gated B2 fusion, line-up reranker, contrastive peak transformer, synthetic-library penalty (#7, #14). v10 is the pipeline every later team model plugs into | Arch 1 attention pooling; Arch 2 LightGBM line-up reranker; Arch 3 contrastive peak transformer | **0.343 (team best, v10)** |
| 8 | @aswin215 | Ensembles; public-approach review; slides | Late-fusion ensemble on the team split (#8); PubChem recall + documentation priors (#10); slide skeleton and figure list (`slides/`) | Arch 1 late-fusion ensemble; Arch 2 recall + priors | 0.224 (recall + priors v3) |

## Leaderboard submissions by member

From `experiments/entries/` (best per model; validation is balanced MRR@25 on `casmi-split-v1` where logged).

| Member | Model | Val MRR@25 | Public LB |
|---|---|---|---|
| 1 | m1 v1: v10 + Arch 1/2 MLPs | 0.875 (reranked) | 0.302 |
| 1 | m1 v3: v10 + Arch 3 | 0.886 (reranked) | 0.316 |
| 3 | B1 mass only | | 0.103 |
| 3 | B2 library search | 0.484 | 0.146 |
| 3 | Residual MLP | 0.714 | 0.138 |
| 3 | Peak-set transformer | | 0.121 |
| 4 | Dual-branch v4 / v5 | 0.687 / 0.747 | 0.217 / 0.211 |
| 6 | Solo pipeline v1 | | 0.243 |
| 7 | Attention pooling v2 | | 0.247 |
| 7 | Line-up reranker v7 | | 0.281 |
| 7 | Contrastive transformer v9 / v10 | 0.874 (v10 reranked) | 0.326 / **0.343** |
| 8 | Late fusion v2 | | 0.200 |
| 8 | Recall + priors v3 | | 0.224 |

## Shared work

Everyone supports these tasks:

- **Final report:** Member 7 leads; Member 1 helps with the draft.
- **Failed approaches:** Member 7 leads. Candidates:
  - Member 1's MLPs raised validation but lowered the board twice (instrument shortcut, then synthetic preference).
  - Member 7's PubChem documentation prior (0.276 vs 0.281).
  - Member 4's library-free reranker.
- **Final model selection:** Member 5 leads.
- **Slides and rehearsal:** Member 8 leads.
- **Peer reviews:** Member 1 collects the 8 forms.
