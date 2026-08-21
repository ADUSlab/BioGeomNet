# BioGeomNet

Geometry-principled, interpretable and parameter-efficient prediction of protein-ligand binding affinity.

BioGeomNet combines geometric and topological descriptors of the protein-ligand interface with equivariant message passing and an auxiliary pair-energy objective. The descriptors include discrete curvature on a marching-cubes molecular surface, Laplace-Beltrami spectra, heat-kernel signatures and persistent homology. The repository also includes a parameter-efficient, Hamiltonian-inspired continuous-depth variant. On the held-out CASF-2016 core set (285 complexes), the three-seed energy-informed ensemble obtains Pearson r = 0.858, R² = 0.701 and RMSE = 1.188 pK.

This repository accompanies the manuscript:

> M. A. Balcı, Ö. Akgüller. *BioGeomNet: An Interpretable and Parameter-Efficient Framework Integrating Discrete Differential Geometry, Persistent Homology and Equivariant Message Passing for Protein-Ligand Binding Affinity Prediction.* (under review).

Supported by TÜBİTAK, project number 125E377.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Install `torch` and `torch-geometric` builds compatible with the local CUDA or
CPU environment. The numbered scripts can also run from the repository root
without an editable installation.

## Data

Only the split definitions (`data/splits/`) and pK labels are distributed here.
The raw PDBbind and CASF-2016 structures are obtained separately and placed under
`data/raw/` (git-ignored); see `data/README.md` and the paths in
`configs/default.yaml`. Every CASF-2016 core complex is excluded from the
training and validation pools, and the three splits are disjoint.

## Pipeline

The pipeline is organised as numbered scripts. Paths and default settings are
defined in `configs/default.yaml`; command-line arguments use OmegaConf dotlist
syntax (for example, `data.split_strategy=temporal`).

```bash
# 0. verify the downloaded data against the index files
python scripts/00_verify_data.py

# 1. build leakage-aware train/val/test splits (test = CASF-2016 core)
python scripts/01_build_splits.py

# 2. featurise complexes into graph records
python scripts/02_featurize.py code=1a30
python scripts/02_featurize.py

# 3. fit the feature standardiser on the training split only
python scripts/03_fit_scaler.py

# 4. train (an optional small-sample overfit check is shown first)
python scripts/04_train.py overfit=32 train.epochs=200
python scripts/04_train.py

# 5. evaluate a checkpoint on the CASF-2016 test set, optionally saving predictions
python scripts/05_evaluate.py ckpt=runs/best.pt save_preds=results/preds_test.csv

# 6. train the reference configuration across seeds
python scripts/06_multiseed.py seeds=1,2,3
python scripts/06_multiseed.py seeds=1,2,3 energy=true

# 7. ensemble the matching checkpoints
python scripts/07_ensemble.py ckpts=runs/painn_energy.pt,runs/painn_energy_seed1.pt,runs/painn_energy_seed2.pt split=test

# 8. statistical protocol: bootstrap CIs, permutation test, paired bootstrap, DeLong
python scripts/08_stats.py

# 9. prediction figures
python scripts/09_pred_figures.py
```

`scripts/verify_gpu.py` prints the available compute device.

## Repository layout

```
biogeomnet/
├── configs/default.yaml         paths and hyperparameters (override on the CLI)
├── scripts/                     numbered pipeline 00 - 09 plus verify_gpu
├── src/biogeomnet/
│   ├── data/                    io, index, splits, dataset, complex_graph, graph, verify
│   │   └── features/            atomic, surface, curvature, spectral, topology, geometry
│   ├── models/                  egnn, painn, hamiltonian
│   └── utils/                   metrics, stats, logging, seed
├── data/splits/                 train/val/test codes and labels.json
├── results/                     per-complex predictions and the ablation table
├── figures/                     figures used in the manuscript
├── requirements.txt
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

## Results

The `results/` directory contains the per-complex predictions of the final ensemble
(`preds_final_ensemble.csv`) and of the EGNN+geometry model (`preds_test.csv`),
and the nine-configuration ablation table (`ablation_results.csv`).

| Configuration | Params (M) | Pearson r | R² | RMSE (pK) |
|:--|--:|--:|--:|--:|
| Atomic-only | 0.32 | 0.750 | 0.555 | 1.448 |
| EGNN + geometry | 0.51 | 0.778 | 0.593 | 1.385 |
| EGNN + attention + reg. | 0.55 | 0.784 | 0.580 | 1.406 |
| EGNN + 3x capacity | 1.74 | 0.764 | 0.576 | 1.413 |
| PaiNN (directional) | 0.89 | 0.814 | 0.653 | 1.279 |
| PaiNN + energy loss | 0.93 | 0.835 | 0.677 | 1.233 |
| Hamiltonian ODE | 0.19 | 0.822 | 0.651 | 1.282 |
| PaiNN ensemble (4 seeds) | — | 0.847 | 0.689 | 1.211 |
| Energy ensemble (3 seeds), final | — | 0.858 | 0.701 | 1.188 |

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

Released under the MIT License. See `LICENSE`.
