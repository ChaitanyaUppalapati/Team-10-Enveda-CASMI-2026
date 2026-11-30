# B3 validation experiment

**Owner:** Member 5 · `baselines.b3_integrated`

B3 extends the original B2 candidate lists with mass/adduct-matched COCONUT candidates. The residual MLP predicts Morgan fingerprints from spectra. LightGBM LambdaRank uses fingerprint similarity together with B2 similarity, mass error, and reference count.

## Reproduce the validation run

1. Open [member5_b3.ipynb](notebooks/member5_b3.ipynb) in Colab and select a T4 GPU.
2. Put the competition ZIP, the built `coconut.parquet`, the saved Member 5 reranker split and library masks, and the shared validation mapping and answer key in `MyDrive/GEN AI HWS/group_project`. Also include the prior B2 training and validation feature tables and `member5_shared_validation_results.csv`. Step 1 lists the core inputs. See [the COCONUT build instructions](../../kaggle/datasets/coconut/README.md).
3. Run the notebook in order. Outputs are written to `group_project/b3/`. The reranker uses 400 molecules for fitting and 100 for a local check. Fingerprint training excludes all 500 and the 2,912 shared validation structures.

## Results

| Method | Shared validation MRR@25 |
|---|---:|
| B2 library search | 0.4753 |
| B2-only LightGBM | 0.5281 |
| Neural pairwise reranker | 0.3994 |
| Expanded candidates with B2 features only | 0.2063 |
| Full B3 | 0.3659 |
| Full B3 model restricted to original candidates, exploratory | 0.5807 |

All shared-validation rows use 2,912 molecules. Full B3 scored 0.6402 on the 100-molecule local check. COCONUT raised shared validation candidate coverage from 2,887 to 2,895 molecules. On the expanded pool, adding the fingerprint feature increased MRR@25 by 0.1596. With the same trained B3 model, expansion at prediction time decreased MRR@25 by 0.2148 (paired 95% bootstrap interval: −0.2258 to −0.2040).

| Validation class | Molecules | B3 on original candidates | Full B3 |
|---|---:|---:|---:|
| 1 | 1,413 | 0.3551 | 0.0788 |
| 2 | 1,499 | 0.7933 | 0.6364 |

Kaggle submission and leaderboard score are pending. The validation workflow runs in the notebook. The standalone training and prediction entry points are placeholders.
