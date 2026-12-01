# Spectrum CNN modules

**Owner:** Member 2.

This folder contains Member 2's 1D CNN and multi-resolution CNN, their shared
implementation in `common/`, and the notebooks used for the Kaggle submissions.

## Kaggle public results

All four submissions completed successfully. Scores are public leaderboard
MRR@25.

| Run | Repository notebook | Scored Kaggle version | Public MRR@25 |
| --- | --- | --- | ---: |
| 1D CNN with training-derived candidates | [1D CNN](arch1_cnn1d/notebooks/member2_cnn_kaggle.ipynb) | [Version 2](https://www.kaggle.com/code/yuyaoding/notebook72cc69f5a8?scriptVersionId=376078941) | 0.027 |
| 1D CNN with mass and reference-count priors | [1D CNN with priors](arch1_cnn1d/notebooks/member2_cnn_mass_priors.ipynb) | [Version 3](https://www.kaggle.com/code/yuyaoding/member2-cnn-mass-priors?scriptVersionId=376096079) | 0.089 |
| 1D CNN with the same priors and COCONUT | [1D CNN with COCONUT](arch1_cnn1d/notebooks/member2_cnn_coconut.ipynb) | [Version 2](https://www.kaggle.com/code/yuyaoding/member2-cnn-coconut?scriptVersionId=376105837) | **0.117** |
| Multi-resolution CNN with the same priors and COCONUT | [Multi-resolution CNN with COCONUT](arch2_multires_cnn/notebooks/member2_multires_cnn_coconut.ipynb) | [Version 1](https://www.kaggle.com/code/yuyaoding/member-2-multi-resolution-cnn-with-coconut?scriptVersionId=376123134) | 0.113 |

The three 1D CNN runs use the same epoch-5 checkpoint. Adding ranking priors
raised the score by 0.062, and expanding the candidate pool with COCONUT added
0.028. With the same candidates and ranking settings, the multi-resolution
CNN scored 0.004 lower than the 1D CNN. The
[experiment entries](../../experiments/entries/) keep `val_mrr` unset for the
team's frozen validation split.

## Reproduce a Kaggle submission

1. Import the repository notebook for the run you want to reproduce. Attach
   the [Enveda CASMI 2026 competition data](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra),
   which provides `train.parquet` and `test.parquet`.
2. Attach the Member 2 runtime Dataset containing `member2_cnn_runtime.zip`
   with the Linux Python 3.13 (`cp313`) wheel for RDKit 2026.03.3. The bundle
   contains the offline model code and the 1D CNN epoch-5 checkpoint.
3. For either COCONUT run, attach the November 2026 snapshot as
   `coconut.parquet`, produced by the [team's COCONUT dataset builder](../../kaggle/datasets/coconut/README.md).
   For the multi-resolution run, also attach the private Member 2 Dataset
   containing `member2_multires_checkpoint.zip` with the epoch-6 weights.
   Ask Member 2 for Dataset access if needed.
4. Use CPU with Internet disabled and select **Save & Run All**. The notebooks
   rebuild candidates from the mounted test file with 10 ppm mass/adduct
   matching and nearest-mass fills. The runs with priors use a 0.25 CNN weight
   in reciprocal-rank fusion. After the saved version succeeds, submit its
   `/kaggle/working/submission.csv` from the competition page.

## Environment and paths

Use Python >=3.10 with the repository dependencies, PyTorch, and exactly
`rdkit==2026.3.3` (the existing `chem` extra). Development checks use pytest and
ruff. Run commands from the repository root; direct entry-point scripts also
resolve imports when invoked from another working directory.

`CASMI_MEMBER2_DIR` overrides `member2_dir` in the architecture YAML. By default,
existing inputs and imported checkpoints are read from `outputs/member2`.
The experiment files under that directory must stay untracked. Training outputs
go to a new `outputs/member2/module_runs/<model-id>.<timestamp>/`, not to the
imported checkpoint path.

## Notebook parity

Both networks use m/z <2200, bin width 1.0, square-root intensities, maximum
aggregation for peaks in the same bin, Morgan radius 2, 1024 fingerprint bits,
and `includeChirality=False`. Fingerprints are generated from the supplied
SMILES without adding a new canonicalization step, matching the notebooks.
The final scoring-safe structure split is checked before training. This split
is a prototype split, distinct from Member 5's frozen validation split.

Multi-resolution means **parallel kernel sizes 3, 7, 15 on the same binned
spectrum**, not different bin widths. Layer names match the imported checkpoints.

Training retains AdamW (lr=0.0003, weight decay=0.0001), prevalence-derived
positive weights clipped to [1,20] (unseen bits get 1), batch size 32,
8 epochs, patience 3 and min loss improvement 0.0001. The best checkpoint and
per-epoch loss/F1/Tanimoto history are written with the run config and data paths.
`--smoke` uses one epoch and two batches per split; those numbers are only a
pipeline check.

## Candidate input contract

Prediction requires two explicit Parquet inputs:

- Spectra: `query_id` (nonempty strings), `mzs`, `intensities`. The notebook
  aliases `ms2_mzs`, `ms2_normalized_intensities` are also accepted.
- Candidate pairs: `query_id`, `inchikey14` (14 uppercase letters), `smiles`
  (or `normalized_smiles`). One row per allowed query/candidate pair, with no
  duplicate pairs, nulls or missing queries.

The candidate provider owns identity consistency (SMILES and scoring key) and
mass/adduct filtering. This module scores exactly the supplied pairs: it does
not create an oracle pool, infer query IDs from true labels, filter by the
validation truth, or perform mass lookup. Unknown or uncovered query IDs are
rejected. Multiple spectra sharing a real `query_id` are mean-pooled in
probability space. Soft Tanimoto scores use candidate chunks of at most 4096;
all supplied candidates are retained, with finite scores and unique pairs.

The model calls `casmi.interfaces.write_scores` to output exactly
`query_id, inchikey14, score`. Schema compatibility alone does not establish
competition quality or frozen-split comparability.

The notebook-compatible chemistry and similarity adapter lives in this folder.
When using shared fingerprint utilities, keep the checkpoints' 1024-bit target
dimension and Morgan settings listed above.

## Prediction modes

Prototype runs must pass `--prototype`. Their output is isolated at:

`outputs/prototype/scores/<model_id>.prototype/<split>.parquet`

`--output-root` changes the base but still adds the prototype subdirectory and
model-ID suffix. Formal `--split val` without `--prototype` deliberately raises
an error until frozen query IDs, candidates and the team split are connected.
With genuine upstream query IDs and supplied candidates, train/test output
uses the standard `outputs/scores/<model_id>/<split>.parquet` convention. No
official validation score is reported by this prototype conversion.

## Commands

See each architecture README for training and prediction commands. To use a
newly trained checkpoint instead of the imported notebook checkpoint, pass
`--checkpoint <run-directory>/best.pt`.

Tests are kept within this Member 2 folder:

```bash
python -m pytest models/spectrum_cnn/tests tests/test_interfaces.py
ruff check models/spectrum_cnn/common models/spectrum_cnn/arch*/train.py models/spectrum_cnn/arch*/predict.py models/spectrum_cnn/tests
```

The imported experimental data, checkpoints and smoke outputs must stay
untracked. The commands here check local module behavior. The scored Kaggle
runs are documented above.
