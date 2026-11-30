# Architecture debate for Member 1's Architecture 3

Three subagents argued the design, each as a deep-learning expert with a different specialty:

- **A:** metric learning and contrastive retrieval.
- **B:** deep learning for MS/MS.
- **C:** generalisation under distribution shift, acting as the constructive skeptic.

| File | What |
|---|---|
| [brief.md](brief.md) | Shared context: task, constraints, team results, top public notebooks |
| [r1_A.md](r1_A.md), [r1_B.md](r1_B.md), [r1_C.md](r1_C.md) | Round 1: independent proposals |
| [r2_B.md](r2_B.md), [r2_A_C.md](r2_A_C.md) | Round 2: critiques of the others, revised joint designs |
| [consensus.md](consensus.md) | The merged design, round-3 votes and amendments, and the round-4 vote |

Rounds 3 and 4:

- **Round 3:** all three voted ACCEPT WITH AMENDMENT. The amendments set numeric gates, made the flag-flipped Arch 2 v1
  the baseline to beat, and changed the actions taken if the diagnosis fails.
- **Round 4:** after the MLP-only constraint was lifted, all three voted KEEP.

Implementation:

- Model code: [`../common/m1_models.py`](../common/m1_models.py).
- Notebook cells: [`../notebooks/m3_cells.py`](../notebooks/m3_cells.py).
- Notebook: `../notebooks/m1_kaggle_v3.ipynb`, built with `build_m1_notebook.py --variant m3`.

## Second debate: Architecture 4 (after v3 scored 0.316)

Same three experts. Files in [`v4/`](v4/): [brief](v4/brief.md), round 1 (`r1_A/B/C.md`), round 2 (`r2_A/B/C.md`) and
the [consensus](v4/consensus.md) with the round-3 votes. All three voted ACCEPT WITH AMENDMENT; all six amendments
were adopted.
