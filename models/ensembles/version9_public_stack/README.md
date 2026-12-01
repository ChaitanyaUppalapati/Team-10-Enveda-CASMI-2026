# models/ensembles/version9_public_stack

**Owner:** Member 8. Version 9: the team's best public leaderboard score, **0.508** (Team 10 B account).

Version 9 is built on public CASMI 2026 Kaggle notebooks. It is not derived from the team's own pipeline
(best 0.343, `models/spectra_pooling/`). The first cell of the notebook, `CREDITS`, names every public source.

## Results

| Split | MRR@25 | Notes |
|---|---|---|
| val (frozen split) | not measured | the notebook only runs inference; it was not run on `data/splits/` |
| Public LB | **0.508** | Team 10 B, rank 1,600 at the course cutoff; screenshot in `results/leaderboard_public_lb.png` |

For comparison, the public base pipeline alone scores about 0.47, and the team's own best pipeline scores 0.343.

## What is here

| Path | What |
|---|---|
| `notebooks/version_9.ipynb` | the submitted notebook, with the outputs of its Kaggle run |
| `results/` | small outputs of that run: stage-by-stage submissions, audit reports, logs and figures |
| `ruff.toml` | turns off linting for the notebook, which embeds public code as-is |

## How it works

1. **Base pipeline (public, about 0.47 on its own).** Candidates come from a 710k pool (training structures and
   COCONUT) within 10 ppm, a 105.9M-structure PubChem tier, and ChEBI, LIPID MAPS and PubChemLite. Three channels score
   them:
   - FPNet, a fingerprint-predicting transformer, followed by LightGBM rankers;
   - a PubChem channel;
   - a second engine with two gradient-boosted rankers.

   The engines are merged by reciprocal-rank fusion. The top 40 are then re-ordered within each molecular formula by
   simulated spectra (GLACIER, ICEBERG, MetFrag-lite).
2. **Layers applied in order** (public unless marked):
   1. neural rescoring;
   2. duplicate removal and mass prior;
   3. N-1c network;
   4. dual-mode mass sync;
   5. GNPS and MassBank libraries (NIST removed);
   6. P5 tail and FR 3–25 re-ranker;
   7. APRIOR and UNIQ;
   8. NPX;
   9. **NPF family prior (Team 10)**;
   10. **E180X 1.1 changes (Team 10)**;
   11. virtual natural-product tier;
   12. **FORMULA check (Team 10, never fired)**;
   13. **DreaMS rescoring (Team 10, crashed and was skipped)**.

The effect of the Team 10 layers on their own was not measured.

## Notes on the results

- `results/` comes from Kaggle's run on the visible test file. That file is a 12-molecule format example, so the
  audit counts describe those 12 molecules. The 0.508 score comes from Kaggle's rerun on the hidden test set.
- Left out of the repository, following `CONTRIBUTING.md`:
  - spectra arrays and parquet files derived from the competition data and external libraries;
  - the model weights (`final_model.pt`);
  - the bundled RDKit binaries, the numba cache, and copies of public code.
