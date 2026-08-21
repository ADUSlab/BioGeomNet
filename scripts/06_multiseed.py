#!/usr/bin/env python
"""Train the reference PaiNN configuration across random seeds.

Each seed runs in a separate process. Existing checkpoints are skipped.

Plain PaiNN seeds (tag painn_seed{N}):
    python scripts/06_multiseed.py seeds=1,2

Energy-informed PaiNN seeds (tag painn_energy_seed{N}):
    python scripts/06_multiseed.py seeds=1,2 energy=true

Use ``scripts/07_ensemble.py`` to evaluate the resulting checkpoints.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_CONFIG = [
    "model.arch=painn",
    "model.dropout=0.2",
    "train.weight_decay=1e-4",
    "model.num_rbf=20",
    "model.n_layers=4",
    "model.hidden=128",
    "train.batch_size=6",
    "train.epochs=60",
    "train.num_workers=8",
]


def main() -> None:
    cli = OmegaConf.from_cli()
    seeds = str(cli.get("seeds", "1,2")).split(",")
    energy = bool(cli.get("energy", False))
    energy_weight = float(cli.get("energy_weight", 0.3))
    default_prefix = "painn_energy_seed" if energy else "painn_seed"
    prefix = str(cli.get("tag_prefix", default_prefix))

    train_args = list(REFERENCE_CONFIG)
    if energy:
        train_args.append(f"train.energy_weight={energy_weight}")

    runs = ROOT / "runs"
    for seed in [s.strip() for s in seeds if s.strip()]:
        tag = f"{prefix}{seed}"
        ckpt = runs / f"{tag}.pt"
        if ckpt.is_file():
            print(f"[multiseed] seed {seed}: {ckpt} exists, skipping")
            continue
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "04_train.py"),
            f"seed={seed}",
            f"tag={tag}",
            *train_args,
        ]
        print(f"[multiseed] seed {seed}: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=ROOT)

    print(f"[multiseed] completed prefix '{prefix}'")


if __name__ == "__main__":
    main()
