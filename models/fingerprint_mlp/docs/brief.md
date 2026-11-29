# Architecture debate brief: Member 1's next MLP for Enveda CASMI 2026

## The task
Kaggle "Enveda CASMI 2026": identify the molecule behind a set of MS/MS spectra. For each test molecule (400 in
test, ~1,213 spectra, several spectra per molecule) submit up to 25 ranked SMILES. Metric: MRR@25 matched on
InChIKey first block (14 chars) after tautomer canonicalisation. Code competition: offline notebook, internet off,
<= 9 h on Kaggle 2x T4 (16 GB each). The public board covers ~30% of test (~125 molecules): one answer moving
rank 2 -> 1 is worth ~0.004, so LB differences under ~0.005 are noise. Final deadline 2026-12-14. 4 submissions
left today (5/day).

## Constraints on what you may propose
- This is a DATA 266 course project. **Member 1 owns the MLP family** (schedule: Arch 1 "MLP fingerprint
  predictor", Arch 2 "MLP + adduct/collision energy"). The architecture you agree on must be **MLP-based** (residual
  MLPs, set/DeepSets MLPs, MLP-Mixer-style, FiLM-conditioned MLPs, dual-encoder MLPs, etc. are fine; attention
  pooling over a molecule's spectra is already used and fine). No transformers/CNNs/GNNs as the core: those belong
  to teammates (Member 2 CNN, Member 3/7 transformer).
- It plugs into the existing pipeline (below) as a first-stage scorer and as reranker features, like Arch 1/2.
- Compute: the base pipeline already takes ~3 h of the 9 h. Member 1 training budget: ~60-90 min per T4, two T4s
  in parallel. Inference over ~1.1M candidate structures (and the reranker's line-ups) must stay cheap.
- Data available offline: competition train.parquet (1.66M training spectra after the split, 247,666 training
  molecules, 66% of them "enveda-180" synthetic-library molecules), RDKit, COCONUT (Nov 2026) and PubChemLite
  (Sep 2026) as candidate pools. **No external spectral libraries** (GNPS/MassBank/MoNA) are attached, and adding
  third-party Kaggle datasets is out of scope for this debate. Don't plan on pretrained third-party weights.
- Test domain: 100% timsTOF, collision energy known for 100% of test spectra (train: 62% timsTOF, CE known 90%).
  Test adducts: [M+H]+ 959, [M-H]- 193, [M+CH2O2-H]- 31, [M+Na]+ 22, [M+NH4]+ 4, [M+K]+ 2, [M+Cl]- 2.
  Test molecules are mostly natural products (NP); validation answers are mostly library standards.

## Code you can read (read-only; do not edit files, do not run Kaggle or git commands)
- `C:\Users\chait\OneDrive\Documents\GEN AI Project\models\fingerprint_mlp\common\m1_models.py`:
  Arch 1 `FingerprintMLP`, Arch 2 `ConditionedRetriever`, `RetrieverEnsemble`, `train_retriever`, scoring helpers.
- `...\models\fingerprint_mlp\notebooks\build_m1_notebook.py`: how they are trained/fused/fed to the reranker.
- `...\models\fingerprint_mlp\README.md`: design notes.
- `...\models\fingerprint_mlp\results\m1_v1_summary.json`: full v1 run summary (all validation numbers).
- `...\experiments\entries\*.yaml`: teammates' logged experiments.

## Pipeline (Member 7's v10 + Member 1's models)
1. Candidate pool: train structures + COCONUT + PubChemLite = 1,097,770 structures; window = precursor mass +-10 ppm
   (validation median 96 candidates, test median 133). 0 test molecules have an empty window.
2. First stage: Member 3's ResidualMLP (1-Da bins, BCE on 2,048 Morgan bits, mean/attention pooling heads) +
   Member 7's contrastive peak transformer (64 peak tokens, 4 layers, InfoNCE with 31 same-mass negatives,
   2 seeds) -> z-score fusion ("fused"). Member 1's models are fused in with weights tuned on validation.
3. Reranker: LightGBM LambdaRank over the top-100 line-up, ~56 features (first-stage scores and their gaps,
   fingerprint likelihoods, exact masses/losses, bond-cleavage explanations, library cosine, Member 1 scores).
4. Synthetic penalty: demote enveda-180 library structures on test (they are known not to be NP answers).

## Results so far (validation = Member 3's casmi-split-v1, balanced MRR@25, 2,912 molecules)
| model | val MRR@25 | public LB |
|---|---|---|
| B1 mass only (M3) | 0.265 | 0.103 |
| B2 library cosine (M3) | | 0.146 |
| M3 ResidualMLP (fp BCE) | 0.728 (mean_tuned head, in v1 run) | 0.138 alone |
| M3 peak-set transformer (fp BCE) | | 0.121 alone |
| M4 dual-branch fp MLP v5 (wide 2048/4096) | 0.747 | 0.211 |
| M4 contrastive dual encoder v2 (0.5-Da bins + NL, 2048/4096, 32 hard negs) | 0.816 (own split protocol) | n/a |
| M8 late fusion / recall priors | 0.687 / 0.499 | 0.200 / 0.224 |
| M7 contrastive peak transformer (2 seeds) | 0.796 | |
| M7 v10 full pipeline (fused 0.825 -> reranked 0.874) | 0.874 | **0.343 (team best)** |
| **M1 Arch 1** FingerprintMLP (4 channels: fragment int + mass defect, neutral-loss int + mass defect; 2048x4; BCE) | 0.671 | |
| **M1 Arch 2** ConditionedRetriever v1 (same channels, FiLM by adduct/CE/instrument/mode, gated pool, InfoNCE 31 same-mass negs, aux BCE 0.3; 1536x3, 16 epochs, 9 min) | 0.752 | |
| M1 v1 pipeline: fused 0.824 -> 0.835 (Arch 2 weight 0.5, Arch 1 weight 0); reranked 0.878 (ablation, "+ member 1 MLPs" chosen) / 0.875 with curated bonus | 0.875 | pending |
| M1 v2 (running now): Arch 2 2048x4, 30 epochs, 63 negs, 2-seed ensemble | | |

Arch 2 v1 training curve: val MRR 0.479 (ep1), 0.649 (4), 0.729 (9), 0.742 (12), 0.747 (15), 0.746 (16); train
InfoNCE 0.51 at the end (cosine LR schedule). Arch 1: 0.406 (ep1) ... 0.699 (12), plateau. On NP-proxy
validation molecules Arch 2 is weak (0.408) vs the transformer (0.634) and ResidualMLP (0.661).

Where the remaining validation loss is after reranking: 88.6% "beaten by a same-formula isomer", 6.1% beaten by a
different formula, 5.2% answer not in the line-up.

**The validation -> LB gap is the elephant:** val 0.875 vs LB 0.343. Validation answers are library standards
that are in the pool (val answers in external pool: 0.409; the reranker's own LB estimate is ~0.31). On test the
answer is often a natural product that is missing from the pool or that the models rank poorly because NP spectra
from timsTOF differ from library spectra.

## Top of the competition (public, 2026-11-29)
- Leaderboard top: 0.562, 0.554, 0.551, 0.549, 0.546 ... rank ~20 is 0.526. We are at 0.343.
- The best public notebooks (0.48-0.51) are a long lineage of stacked public work. Their ingredients:
  - **External spectral libraries** (rebuilt GNPS, MassBank, MoNA, MSnLib) with an "overlay": promote a library hit
    to rank 1 if spectral cosine >= 0.80-0.85. Turning it off costs ~0.007. Test (timsTOF) spectra match library
    spectra of the same structure at lower cosines than library spectra match each other.
  - **FPNets**: fingerprint-prediction networks (spectrum -> fingerprint) used to score large candidate sets
    (PubChem channel); a public "fold-safe FPNet". Retraining a better-Tanimoto FPNet *lost* on the board
    (+26.5% offline Tanimoto, -0.02 to -0.05 LB): offline fingerprint accuracy did not transfer.
  - **Spectrum-structure scorers** (bgunshui's "neural ensemble", v80 scorer) re-ordering the top ~40.
  - **FRNet**: a learned fragment re-ranker on ranks 3-25.
  - **Candidate generation**: "analog propagation" / P5 tail: generate one-step derivatives of library analogs;
    one notebook enumerated 47.7M one-step derivatives (methyl/hydroxyl/acetyl/sugar on/off, +-1 double bond) of a
    710k pool and scored them with FPNets + a learned "is this derivative real" prior: +0.004 LB.
  - **Neighbour network**: test molecules with similar spectra share candidate evidence (+0.004-0.006).
  - **Priors**: adduct prior (which adducts a structure is recorded with), PubChem popularity, uniqueness
    (one structure per molecule), NP/E180 priors.
  - A finding: in the "weak group" (no library match > 0.825, positive mode only), the answer is either at rank 1
    or missing from the list: re-ranking cannot help there; candidate coverage can.

## The question
Propose (round 1), then debate (round 2+), and agree on **one MLP-based architecture** (with its loss, inputs,
negatives, training schedule and how it enters the pipeline) for Member 1's next model that is most likely to
raise the **public LB**, not just validation, within the constraints above. Concrete hyperparameters, expected gain
and the specific risk you are guarding against are required. Prefer changes that can be checked on validation
(including the NP-proxy and isomer-heavy slices) before spending a submission.
