#!/usr/bin/env python
"""Fit feature and target standardisers on the training split.

Run:
    python scripts/03_fit_scaler.py

Writes the fitted parameters to ``<processed_root>/scaler.npz``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf  # noqa: E402

from biogeomnet.data.dataset import fit_standardizer, read_split  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402


def main() -> None:
    cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.from_cli())
    log = get_logger("scaler", cfg.logging.level)

    train_codes = read_split(cfg.paths.splits_root, "train")
    log.info("Fitting standardiser on %d training codes", len(train_codes))
    scaler = fit_standardizer(train_codes, cfg.paths.processed_root)

    out = Path(cfg.paths.processed_root) / "scaler.npz"
    scaler.save(out)
    log.info("y_mean=%.3f y_std=%.3f", scaler.y_mean, scaler.y_std)
    log.info("Wrote scaler to %s", out)


if __name__ == "__main__":
    main()
