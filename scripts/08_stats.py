#!/usr/bin/env python
"""Statistical comparisons on the CASF-2016 test set.

Computes, on already-trained checkpoints:
  * bootstrap 95% CIs for Pearson / RMSE / R2 of each model,
  * a permutation test for the significance of the main model's correlation,
  * paired bootstrap tests for the difference (main vs each baseline) in Pearson
    and RMSE,
  * a DeLong test comparing ROC-AUCs after binarising affinity at a pK threshold.

Run:
    python scripts/08_stats.py
    python scripts/08_stats.py pk_threshold=6.0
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
from biogeomnet.utils import stats  # noqa: E402
from biogeomnet.utils.inference import predict_checkpoint  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402

DEFAULT_MAIN_CHECKPOINTS = (
    "runs/painn.pt,runs/painn_seed1.pt,"
    "runs/painn_seed2.pt,runs/painn_seed3.pt"
)


def group_predict(ckpts, loader, scaler, device, amp):
    predictions = []
    targets = None
    for checkpoint in ckpts:
        if Path(checkpoint).is_file():
            pred, targets = predict_checkpoint(
                checkpoint,
                loader,
                scaler,
                device,
                amp,
            )
            predictions.append(pred)
    if not predictions or targets is None:
        raise ValueError("No valid checkpoints were supplied")
    return np.mean(predictions, axis=0), targets


def main() -> None:
    cli = OmegaConf.from_cli()
    cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), cli)
    log = get_logger("stats", cfg.logging.level)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    groups: dict[str, list[str]] = {
        "PaiNN-ens": str(cli.get("main", DEFAULT_MAIN_CHECKPOINTS)).split(","),
        "EGNN+geom": str(cli.get("egnn", "runs/best.pt")).split(","),
        "atomic-only": str(cli.get("atomic", "runs/atomic_only.pt")).split(","),
    }
    pk_threshold = float(cli.get("pk_threshold", 7.0))
    n_boot = int(cli.get("n_boot", 10000))

    scaler = Standardizer.load(Path(cfg.paths.processed_root) / "scaler.npz")
    codes = read_split(cfg.paths.splits_root, "test")
    ds = BioGeomDataset(codes, cfg.paths.processed_root, scaler)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    preds = {}
    true = None
    for name, ckpts in groups.items():
        ckpts = [c for c in ckpts if Path(c).is_file()]
        if not ckpts:
            log.warning("Skipping %s: no checkpoints found", name)
            continue
        preds[name], true = group_predict(ckpts, loader, scaler, device, amp)

    if true is None:
        raise FileNotFoundError("No model checkpoints were found")

    log.info("Test complexes: %d", len(true))
    log.info("=== Per-model metrics with 95%% bootstrap CI (n=%d) ===", n_boot)
    for name, p in preds.items():
        metric_functions = [
            ("Pearson", stats.pearson),
            ("RMSE", stats.rmse),
            ("R2", stats.r2),
        ]
        for label, fn in metric_functions:
            ci = stats.bootstrap_ci(p, true, fn, n_boot=n_boot, seed=0)
            log.info(
                "%-12s %-7s %.3f  [%.3f, %.3f]",
                name,
                label,
                ci["point"],
                ci["lo"],
                ci["hi"],
            )

    main_name = "PaiNN-ens"
    if main_name in preds:
        pt = stats.permutation_corr(preds[main_name], true, n_perm=n_boot, seed=0)
        log.info(
            "=== %s correlation permutation test: r=%.3f, p=%.2g ===",
            main_name,
            pt["r"],
            pt["p_value"],
        )

        log.info("=== Paired bootstrap: %s vs baselines ===", main_name)
        for name in preds:
            if name == main_name:
                continue
            d_pearson = stats.paired_bootstrap_diff(
                preds[main_name], preds[name], true,
                stats.pearson, True, n_boot=n_boot, seed=0,
            )
            d_rmse = stats.paired_bootstrap_diff(
                preds[main_name], preds[name], true,
                stats.rmse, False, n_boot=n_boot, seed=0,
            )
            log.info(
                "vs %-12s ΔPearson %+.3f [%+.3f, %+.3f] p=%.2g | "
                "ΔRMSE %+.3f [%+.3f, %+.3f] p=%.2g",
                name,
                d_pearson["diff"], d_pearson["lo"], d_pearson["hi"], d_pearson["p_value"],
                d_rmse["diff"], d_rmse["lo"], d_rmse["hi"], d_rmse["p_value"],
            )

        labels = (true >= pk_threshold).astype(int)
        log.info(
            "=== DeLong AUC test (binder if pK>=%.1f, n_pos=%d/%d) ===",
            pk_threshold,
            int(labels.sum()),
            len(labels),
        )
        if 0 < labels.sum() < len(labels):
            for name in preds:
                if name == main_name:
                    continue
                dl = stats.delong_test(preds[main_name], preds[name], labels)
                log.info(
                    "vs %-12s AUC %.3f vs %.3f  z=%.2f  p=%.2g",
                    name,
                    dl["auc_a"],
                    dl["auc_b"],
                    dl["z"],
                    dl["p_value"],
                )
        else:
            log.warning("Threshold gives a degenerate split; set pk_threshold differently.")


if __name__ == "__main__":
    main()
