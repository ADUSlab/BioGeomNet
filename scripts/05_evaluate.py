#!/usr/bin/env python
"""Evaluate a trained checkpoint on a data split.

Run:
    python scripts/05_evaluate.py
    python scripts/05_evaluate.py split=val
    python scripts/05_evaluate.py ckpt=runs/best.pt save_preds=preds.csv

Prints RMSE, MAE, Pearson R, and R2 on the real pK scale, and optionally writes
per-complex predictions to a CSV for error analysis.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
    log = get_logger("eval", cfg.logging.level)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(str(cli.get("ckpt", Path(cfg.logging.run_dir) / "best.pt")))
    split = str(cli.get("split", "test"))
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    scaler = Standardizer.load(Path(cfg.paths.processed_root) / "scaler.npz")
    codes = read_split(cfg.paths.splits_root, split)
    ds = BioGeomDataset(codes, cfg.paths.processed_root, scaler)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    log.info("Evaluating %s split: %d complexes from %s", split, len(ds), ckpt_path)

    preds, trues = predict_checkpoint(ckpt_path, loader, scaler, device, amp)

    met = regression_metrics(preds, trues)
    log.info(
        "%s | RMSE %.3f  MAE %.3f  Pearson %.3f  R2 %.3f",
        split, met["rmse"], met["mae"], met["pearson"], met["r2"],
    )

    save_preds = cli.get("save_preds", None)
    if save_preds:
        with open(save_preds, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["code", "pred_pK", "true_pK"])
            for c, p, t in zip(ds.codes, preds, trues):
                w.writerow([c, f"{p:.4f}", f"{t:.4f}"])
        log.info("Wrote predictions to %s", save_preds)


if __name__ == "__main__":
    main()
