#!/usr/bin/env python
"""Plot ensemble predictions and residuals for the CASF-2016 test set.

    python scripts/09_pred_figures.py

Outputs PNG and PDF figures and a per-complex prediction table.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

from biogeomnet.data.dataset import BioGeomDataset, Standardizer, read_split
from biogeomnet.utils.inference import predict_checkpoint
from biogeomnet.utils.metrics import regression_metrics

mpl.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.family": "DejaVu Sans",
    }
)
PLOT_COLOR = "#7B1E3A"
DEFAULT_CHECKPOINTS = (
    "runs/painn_energy.pt,runs/painn_energy_seed1.pt,"
    "runs/painn_energy_seed2.pt"
)


def main() -> None:
    cli = OmegaConf.from_cli()
    cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), cli)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = Standardizer.load(Path(cfg.paths.processed_root) / "scaler.npz")
    codes = read_split(cfg.paths.splits_root, "test")
    ds = BioGeomDataset(codes, cfg.paths.processed_root, scaler)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    checkpoint_args = str(cli.get("ckpts", DEFAULT_CHECKPOINTS)).split(",")
    checkpoints = [path.strip() for path in checkpoint_args if Path(path.strip()).is_file()]
    if not checkpoints:
        raise FileNotFoundError("No ensemble checkpoints were found")

    predictions = []
    true = None
    for checkpoint in checkpoints:
        pred, true = predict_checkpoint(checkpoint, loader, scaler, device, amp)
        predictions.append(pred)
    pred = np.mean(predictions, axis=0)

    metrics = regression_metrics(pred, true)
    r = metrics["pearson"]
    rmse = metrics["rmse"]
    mae = metrics["mae"]
    r2 = metrics["r2"]

    results_path = Path("results/preds_final_ensemble.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["code", "pred_pK", "true_pK"])
        for code, prediction, target in zip(ds.codes, pred, true):
            writer.writerow([code, f"{prediction:.4f}", f"{target:.4f}"])

    figure_dir = Path(str(cli.get("figure_dir", "figures")))
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    lim = [min(true.min(), pred.min()) - 0.5, max(true.max(), pred.max()) + 0.5]
    ax.plot(lim, lim, ls="--", color="black", lw=1, zorder=1, label="y = x")
    b, a = np.polyfit(true, pred, 1)
    xs = np.array(lim)
    ax.plot(
        xs,
        a + b * xs,
        color=PLOT_COLOR,
        lw=1.6,
        zorder=2,
        label=f"fit: y={b:.2f}x+{a:.2f}",
    )
    err = np.abs(pred - true)
    sc = ax.scatter(
        true,
        pred,
        c=err,
        cmap="viridis_r",
        s=28,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.3,
        zorder=3,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Absolute error (pK)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Experimental affinity (pK)")
    ax.set_ylabel("Predicted affinity (pK)")
    ax.set_title("CASF-2016 ensemble predictions")
    txt = (
        f"Pearson r = {r:.3f}\n"
        f"$R^2$ = {r2:.3f}\n"
        f"RMSE = {rmse:.3f}\n"
        f"MAE = {mae:.3f}\n"
        f"n = {len(true)}"
    )
    ax.text(
        0.04,
        0.96,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round", "fc": "white", "ec": "#ccc"},
    )
    ax.legend(loc="lower right", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(figure_dir / f"fig8_prediction_scatter.{ext}")
    plt.close(fig)

    resid = pred - true
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(resid, bins=30, color=PLOT_COLOR, alpha=0.85, edgecolor="white")
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_xlabel("Residual (predicted − experimental, pK)")
    axes[0].set_ylabel("Number of complexes")
    axes[0].set_title(f"Residual distribution (mean {resid.mean():+.3f}, SD {resid.std():.3f})")
    axes[1].scatter(
        true,
        resid,
        c=PLOT_COLOR,
        s=22,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.3,
    )
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_xlabel("Experimental affinity (pK)")
    axes[1].set_ylabel("Residual (pK)")
    axes[1].set_title("Residuals versus experimental affinity")
    for ext in ("png", "pdf"):
        fig.savefig(figure_dir / f"fig9_residual_analysis.{ext}")
    plt.close(fig)

    print(f"Done. n={len(true)}  r={r:.3f}  R2={r2:.3f}  RMSE={rmse:.3f}  MAE={mae:.3f}")
    print(f"Figures written to {figure_dir}; predictions written to {results_path}")


if __name__ == "__main__":
    main()
