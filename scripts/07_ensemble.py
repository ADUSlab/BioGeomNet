#!/usr/bin/env python
"""Evaluate an ensemble of checkpoints on a data split.

Reports each checkpoint's metrics, the mean +/- std across checkpoints, and the
ensemble metrics (averaging predictions). Prediction order is consistent across
checkpoints because they share the split and processed records.

Run:
    python scripts/07_ensemble.py
    python scripts/07_ensemble.py \
        ckpts=runs/painn.pt,runs/painn_seed1.pt,runs/painn_seed2.pt split=test
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from biogeomnet.data.dataset import BioGeomDataset, Standardizer, read_split  # noqa: E402
from biogeomnet.utils.inference import predict_checkpoint  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402
from biogeomnet.utils.metrics import regression_metrics  # noqa: E402


def main() -> None:
    cli = OmegaConf.from_cli()
    cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), cli)
    log = get_logger("ensemble", cfg.logging.level)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    default_ckpts = "runs/painn.pt,runs/painn_seed1.pt,runs/painn_seed2.pt"
    ckpts = [c.strip() for c in str(cli.get("ckpts", default_ckpts)).split(",") if c.strip()]
    ckpts = [c for c in ckpts if Path(c).is_file()]
    if not ckpts:
        log.error("No checkpoints found. Pass ckpts=... or run 06_multiseed.py first.")
        return
    split = str(cli.get("split", "test"))

    scaler = Standardizer.load(Path(cfg.paths.processed_root) / "scaler.npz")
    codes = read_split(cfg.paths.splits_root, split)
    ds = BioGeomDataset(codes, cfg.paths.processed_root, scaler)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    log.info("Ensemble on %s split: %d complexes, %d checkpoints", split, len(ds), len(ckpts))

    all_preds, trues = [], None
    rows = []
    for c in ckpts:
        p, t = predict_checkpoint(c, loader, scaler, device, amp)
        trues = t
        all_preds.append(p)
        met = regression_metrics(p, t)
        rows.append((Path(c).stem, met))
        log.info("%-18s | RMSE %.3f  Pearson %.3f  R2 %.3f", Path(c).stem,
                 met["rmse"], met["pearson"], met["r2"])

    predictions = np.stack(all_preds, axis=0)
    for key in ("rmse", "pearson", "r2"):
        vals = np.array([r[1][key] for r in rows])
        log.info("per-seed %-8s mean %.3f  std %.3f", key, vals.mean(), vals.std())

    ens = regression_metrics(predictions.mean(axis=0), trues)
    log.info("ENSEMBLE (%d) | RMSE %.3f  MAE %.3f  Pearson %.3f  R2 %.3f",
             len(ckpts), ens["rmse"], ens["mae"], ens["pearson"], ens["r2"])


if __name__ == "__main__":
    main()
