# v2 Kaggle run (2026-12-01)

Output of `solo/kaggle/casmi_solo_inference.ipynb` on Kaggle (CPU), with the v2 artifacts (synthetic-library
demotion, `solo/scripts/add_syn_tier.py`). These are predictions on the visible test file, not competition data.

- `submission.csv`: 400 molecules, 25 guesses each.
- `submission.timings.json`: 62.3 s in total, 5.2 GB peak RAM.

**Kaggle vs local.** The demotion ran as intended, but the Kaggle file is not byte-identical to the local v2 run,
unlike v1. The top-1 guess matches for 370 of 400 molecules. Where the 25-guess sets differ, it is usually one or
two candidates near the bottom of the list. Locally, CPU and MPS give identical lists, so the gap comes from the
Kaggle environment (most likely library versions that changed since the v1 run). Not yet investigated.
