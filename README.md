# Team 10: Enveda CASMI 2026, Molecule ID from Mass Spectra

Kaggle competition: <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra>

Given MS/MS spectra, rank candidate molecular structures. Scoring is **MRR@25**, matched on the first 14 characters of the InChIKey (RDKit 2026.03.3). The final pipeline runs as an **offline Kaggle notebook within 9 hours**.

> Owner: Member 2 (final README). Member 1 wrote this first draft. See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow and ownership.

## Repository layout

| Path | Purpose | Owner |
|------|---------|-------|
| `src/casmi/interfaces.py` | **Shared contract**: spectrum schema, CandidateScores format, `ModelRunner` protocol | M1 + M5 |
| `src/casmi/utils/` | config/paths, parquet IO, seeding, logging | M1 |
| `src/casmi/data/` | load train/test parquet, schema checks | M2 |
| `src/casmi/preprocess/` | label filter, peak cleanup, deisotope, sqrt, binning | M2 |
| `src/casmi/fingerprints/` | Morgan fingerprints (shared training targets) | M1 |
| `src/casmi/retrieval/` | rank candidates by predicted fingerprint | M1 |
| `src/casmi/candidates/` | COCONUT / PubChem candidate pools, mass lookup, coverage audit | M4 |
| `src/casmi/evaluation/` | MRR@25 scorer, structure-level split, bootstrap, per-class metrics | M5 |
| `src/casmi/submission/` | `submission.csv` writer and checker | M6 |
| `baselines/b0_placeholder/` | B0: format-valid placeholder submission | M6 |
| `baselines/b1_mass_only/` | B1: mass-only baseline | M3 |
| `baselines/b2_library_search/` | B2: cosine / modified-cosine library search (reference for improvement) | M3 |
| `baselines/b3_integrated/` | B3: best fingerprint model + COCONUT + reranker | M5 |
| `models/fingerprint_mlp/` | MLP fingerprint predictor; conditioned contrastive MLPs (adduct/CE), run in the offline pipeline | M1 |
| `models/spectrum_cnn/` | 1D CNN on binned spectra; multi-resolution CNN | M2 |
| `models/spectrum_encoders/` | Residual MLP; peak-set transformer | M3 |
| `models/spectrum_formula/` | Dual-branch spectrum + formula; contrastive spectrum-molecule | M4 |
| `models/rerankers/` | LightGBM LambdaRank; neural pairwise reranker | M5 |
| `models/compact/` | Distilled student; quantized predictor | M6 |
| `models/spectra_pooling/` | Attention pooling; DeepSets pooling over a molecule's spectra | M7 |
| `models/ensembles/` | Late fusion; PubChem recall + priors (with a stacked meta-learner) | M8 |
| `kaggle/` | Offline inference notebook + Kaggle Dataset builders | M6 (COCONUT: M4) |
| `notebooks/` | Data loading and EDA notebooks | M2 |
| `experiments/` | One YAML per run, built into `LOG.md`; leaderboard screenshots | all / M1 / M6 |
| `docs/` | Competition summary, public approaches, error analysis, ablations, runtime | M7 / M8 / M5 / M6 |
| `report/`, `slides/` | Final report; presentation | M7; M8 |
| `configs/paths.yaml` | Local vs. Kaggle path roots | M1 |

## How integration works

Every model and baseline writes its predictions in one format:

```
outputs/scores/<model_id>/<split>.parquet    columns: query_id, inchikey14, score  (higher = better)
```

```python
from casmi.interfaces import write_scores, read_scores
write_scores(scores_df, model_id="fingerprint_mlp.arch1_mlp", split="val")
```

Rerankers, pooling, ensembles, B3, the scorer and the submission writer read only this format, so any model can be swapped in without code changes elsewhere.

## Quick start

```bash
pip install -e ".[all]"
pytest
python -m casmi.fingerprints.morgan     # shared Morgan targets (radius 2, 2048 bits) -> data/processed/fingerprints/
python experiments/build_log.py         # experiments/entries/*.yaml -> experiments/LOG.md + score_over_time.png
```

Place competition data under `data/raw/` (see [data/README.md](data/README.md)). Load the fingerprint targets
anywhere with `casmi.fingerprints.morgan.load_targets(processed_dir)`; row *i* of the matrix is row *i* of
its own index file, `morgan_r{radius}_{bits}_index.parquet` (`inchikey14`, `smiles`, `parsed`).

## Results

Best public leaderboard score per member (MRR@25, about 30% of test):

| Member | Best submission | Public LB |
|---|---|---|
| 7 | Contrastive peak transformer + line-up reranker + synthetic penalty (v10) | **0.343** |
| 1 | v10 + Member 1's flag-free MLP retriever (Arch 3) | 0.316 |
| 4 | Contrastive ensemble + PubChem union ranking, prior-strength tuned (K10) | 0.273 |
| 6 | Solo end-to-end pipeline | 0.243 |
| 8 | PubChem recall + priors | 0.224 |
| 3 | B2 library search (the reference baseline) | 0.146 |
| 2 | [1D CNN with a COCONUT candidate pool](https://www.kaggle.com/code/yuyaoding/member2-cnn-coconut?scriptVersionId=376105837) | 0.117 |

The team's best is 0.343 against 0.146 for B2. Every scored submission, per member, is in
[docs/contribution_table.md](docs/contribution_table.md#leaderboard-submissions-by-member).

Member 1's board tests on top of v10 (same notebook, one change at a time):

| Run | Change from v10 | Public LB |
|---|---|---|
| v3 | + flag-free MLP retriever (Arch 3) | 0.316 |
| v4 control | synthetic enveda-180 structures removed (not demoted); learned reranker sets rank 1; team models only | 0.277 |
| v4 | the v4 control + Member 1's Arch 4 models | 0.295 |
| v5.0 | + external-library identity search (GNPS + MassBank) | not submitted |

- Arch 4 adds 0.018 over its matched control, but removing the synthetic structures costs 0.066 against v10. So
  v10's demotion of those structures (moved to the end of the top 25, never removed) stays in every later run.
- v5.0 was not submitted. On validation, letting training-library matches set rank 1 cost 0.061 on answers with no
  training spectra, the group most like the hidden test. v5.0b uses external-library matches only, at a stricter
  cosine cutoff, and ships only if wrong matches cost little on validation; it is running now.

- **Every run:** one YAML per run in [`experiments/entries/`](experiments/entries/). `python experiments/build_log.py`
  builds `experiments/LOG.md` and the score-over-time chart from them.
- **Who did what:** [docs/contribution_table.md](docs/contribution_table.md).
