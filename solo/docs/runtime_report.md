# Offline runtime and memory report (solo pipeline)

**Owner:** Member 6. **Date:** 2026-11-27. **Pipeline:** `solo/scripts/predict.py`, run by
`solo/kaggle/casmi_solo_inference.ipynb`.

**Bottom line.** Inference on a test set the size of the hidden one (about 400 molecules, 1,500 spectra) takes
about **30 seconds** and peaks at **about 4 GB of RAM**, on GPU or CPU. The 9-hour Kaggle limit leaves a
margin of more than **1,000×**. The pipeline has already run successfully on Kaggle offline. Its output is
identical to the local run. It scored **0.243 on the public leaderboard** (submitted 2026-11-27).

**v2 (2026-12-01)** adds the synthetic-library demotion. On Kaggle (CPU) it ran in 62 s with a 5.2 GB peak; see
`solo/results/v2_kaggle/` for the output and a note on small Kaggle-vs-local differences.

## What runs at submission time

All heavy work is done beforehand and shipped as one private Kaggle dataset (2.8 GB):

| Artifact | Size | Content |
|---|---|---|
| `pool.parquet` | 0.16 GB | 3,258,482 candidate structures: training + COCONUT + PubChemLite + PubChem literature slice |
| `fp_all.npz` | 0.83 GB | Packed Morgan fingerprints (r = 2, 2048 bits) for every candidate |
| `library_v1.npz` | 1.6 GB | 2,415,808 binned training spectra for library search |
| `s3/*/model.pt` | 4 × 0.24 GB | Four out-of-fold spectrum-to-fingerprint MLPs, whose logits are averaged |
| `ranker.txt` | < 1 MB | LightGBM LambdaRank reranker |
| `code/` | < 1 MB | `casmi_solo` package and `predict.py` |

No RDKit, no internet and no training run inside the notebook. It needs only torch, LightGBM, scipy,
pyarrow and pandas, all of which Kaggle images already include.

## Runtime per stage

Measured on an Apple-silicon Mac. CPU runs were limited to 4 threads (`OMP_NUM_THREADS=4`) to mimic a Kaggle
CPU session. Times are in seconds.

| Stage | 400 mol, GPU | 400 mol, CPU | 1,600 mol, GPU | 1,600 mol, CPU |
|---|---|---|---|---|
| Load artifacts | 4.6 | 3.0 | 3.6 | 3.5 |
| Read and bin test spectra | 0.1 | 0.1 | 0.3 | 0.3 |
| S3 fingerprint inference (4 models) | 0.3 | 0.4 | 1.1 | 1.8 |
| Candidate windows, features, reranking | 22.7 | 22.7 | 88.0 | 100.2 |
| Write submission | 0.0 | 0.0 | 0.0 | 0.0 |
| **Total** | **27.8** | **26.2** | **93.0** | **105.9** |
| Peak RAM (GB) | 3.0 | 3.8 | 3.9 | 3.1 |

- **One stage dominates (> 85%):** building candidate features and reranking. For each molecule this
  looks up the mass window, scores library cosine and fingerprint similarity, and runs LightGBM. It is
  CPU-bound, so a GPU barely helps; the neural network takes under 2 seconds even on CPU.
- **Time grows linearly** at about 0.06 seconds per molecule. Four times the molecules took 3.5 to 4 times as long.
- **Memory stays flat** as the test grows. It is dominated by the loaded artifacts, not by the test.

The 1,600-molecule rows come from repeating the placeholder test four times under new molecule IDs. That
covers a hidden test up to four times larger than announced.

## Margin against the 9-hour limit

| Scenario | Estimated time | Share of 9 h |
|---|---|---|
| Announced hidden test (≈ 400 mol), measured locally | ≈ 0.5 min | 0.1% |
| Same, assuming a Kaggle CPU 10× slower than measured | ≈ 5 min | 1% |
| Four times the announced size, 10× slower CPU | ≈ 18 min | 3% |

Kaggle sessions provide far more RAM than the measured 4 GB peak. Attaching the 2.8 GB dataset is the slowest
step of a Kaggle run, and it happens before the time limit begins.

**What the margin allows.** The current pool size and model count are nowhere near the limit. Several
times more candidates, more models, or heavier rerankers would all still fit comfortably. The real limit
is how large a Kaggle dataset can be, not compute time.

## Correctness checks

- **CPU and GPU give identical results.** All 400 ranked lists match exactly, not just the top 1.
- **Results are deterministic.** Each of the 4 repeated copies in the stress test gives the same list as the
  single run.
- **Kaggle matches local.** The `submission.csv` written by the offline Kaggle notebook matched the local
  run, and every molecule had 25 guesses.
- **The output is checked before submission.** The notebook confirms the IDs match the test set exactly and
  that no molecule has more than 25 guesses.
- **No molecule is left short.** When a molecule's 10 ppm window has fewer than 25 candidates, inference
  widens it to 30 ppm. Every molecule gets 25 guesses on the placeholder test.

## Failure modes handled

| Risk | Handling |
|---|---|
| Kaggle stores the dataset's `code/` and `s3/` folders as `.zip` files | The notebook extracts them into `/kaggle/working/art` and links the large files instead of copying them. Both zip layouts were tested locally on a simulated `/kaggle/input` |
| No GPU in the session | Inference picks CUDA, then MPS, then CPU. The CPU path was measured above and is just as fast |
| Library versions on Kaggle differ from local ones | The model is a plain `state_dict` and the ranker is LightGBM's text format; both load on any torch 2.x or LightGBM 4.x |
| Test molecule with no plausible neutral mass | The molecule gets the placeholder guess `C` instead of crashing the run, so the submission stays valid. A built-in check also confirms the IDs, that no field is empty and that no molecule has more than 25 guesses |

## How to reproduce

```bash
python solo/scripts/package_artifacts.py --s3 s3_mlp_k4_f0,s3_mlp_k4_f1,s3_mlp_k4_f2,s3_mlp_k4_f3 \
    --ranker rerank_pc_k4_c1x_splitv1 --sources coconut,pcl,pc
OMP_NUM_THREADS=4 python solo/scripts/predict.py --test data/raw/test.parquet \
    --artifacts data/kaggle_artifacts --device cpu --out outputs/submission.csv
# timings and peak RAM are written to outputs/submission.timings.json
```

On Kaggle, the notebook prints the same timing JSON at the end of the run. The first Kaggle submission used
artifacts packaged before timing was added, so its Kaggle-side numbers will come from the next run.
