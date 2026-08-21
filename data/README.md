# Data

This repository distributes the split definitions and pK labels, but not the
underlying structures.

- `splits/train.txt` — 17,242 PDB codes (PDBbind v2020 general + refined, core removed)
- `splits/val.txt`   — 1,916 PDB codes
- `splits/test.txt`  — 285 PDB codes (CASF-2016 core)
- `splits/labels.json` — PDB code -> experimental pK

These files are the output of `scripts/01_build_splits.py`. Every CASF-2016 core
complex is removed from the train/val pool and the three splits are disjoint
(structure-level leakage guard).

## Raw structures

Obtain PDBbind and CASF-2016 from their providers under their own terms and place
them under `data/raw/` (git-ignored), matching the paths in `configs/default.yaml`:

- PDBbind: http://www.pdbbind.org.cn
- CASF-2016: http://www.pdbbind.org.cn/casf.php
