#!/usr/bin/env python
"""Train a BioGeomNet model.

Optional small-sample overfit check:
    python scripts/04_train.py overfit=32 train.epochs=200

Full training:
    python scripts/04_train.py

Reads paths from configs/default.yaml; model/train hyperparameters are defined
here and overridable on the CLI (e.g. train.batch_size=8 model.hidden=96).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from biogeomnet.data.dataset import (  # noqa: E402
    GEOM_GLOBAL_DIM,
    NODE_FEATURE_DIM,
    BioGeomDataset,
    Standardizer,
    read_split,
)
from biogeomnet.data.features.atomic import FEATURE_DIM as ATOMIC_DIM  # noqa: E402
from biogeomnet.models import build_model  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402
from biogeomnet.utils.metrics import regression_metrics  # noqa: E402
from biogeomnet.utils.seed import set_seed  # noqa: E402

DEFAULTS = OmegaConf.create(
    {
        "overfit": 0,
        "model": {
            "arch": "egnn", "hidden": 128, "n_layers": 4, "num_rbf": 16, "cutoff": 8.0,
            "dropout": 0.1, "attention": False, "use_geom_node": True, "use_geom_global": True,
            "energy_head": False, "ode_steps": 6,
        },
        "train": {
            "epochs": 120,
            "batch_size": 8,
            "accum_steps": 4,
            "lr": 3.0e-4,
            "weight_decay": 1.0e-5,
            "grad_clip": 5.0,
            "patience": 20,
            "num_workers": 4,
            "amp": True,
            "energy_weight": 0.0,
            "energy_reg": 1.0e-3,
        },
    }
)


def build_loader(codes, processed_root, scaler, batch_size, shuffle, num_workers):
    ds = BioGeomDataset(codes, processed_root, scaler)
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


@torch.no_grad()
def evaluate(model, loader, scaler, device, amp):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(batch)
        preds.append(scaler.decode_y(out.float().cpu().numpy()))
        trues.append(scaler.decode_y(batch.y.float().cpu().numpy()))
    if not preds:
        raise ValueError("Cannot evaluate an empty dataset")
    return regression_metrics(np.concatenate(preds), np.concatenate(trues))


def main() -> None:
    cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), DEFAULTS, OmegaConf.from_cli())
    set_seed(cfg.seed)
    log = get_logger("train", cfg.logging.level)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.train.amp) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    log.info("Device: %s | bfloat16 autocast: %s", device, amp)

    scaler = Standardizer.load(Path(cfg.paths.processed_root) / "scaler.npz")
    proc = cfg.paths.processed_root

    if int(cfg.overfit) > 0:
        cfg.train.accum_steps = 1
        codes = read_split(cfg.paths.splits_root, "train")[: int(cfg.overfit)]
        train_codes, val_codes = codes, codes
        log.info("Small-sample overfit run on %d complexes", len(codes))
    else:
        train_codes = read_split(cfg.paths.splits_root, "train")
        val_codes = read_split(cfg.paths.splits_root, "val")

    train_ds, train_loader = build_loader(
        train_codes, proc, scaler, cfg.train.batch_size, True, cfg.train.num_workers
    )
    val_ds, val_loader = build_loader(
        val_codes, proc, scaler, cfg.train.batch_size, False, cfg.train.num_workers
    )
    if not train_ds or not val_ds:
        raise ValueError(f"Empty processed split: train={len(train_ds)}, val={len(val_ds)}")
    log.info("train=%d val=%d", len(train_ds), len(val_ds))

    use_energy = float(cfg.train.energy_weight) > 0.0
    if use_energy:
        cfg.model.energy_head = True
        if cfg.model.arch != "painn":
            log.warning(
                "energy_weight>0 but arch is %s; the energy head is PaiNN-only",
                cfg.model.arch,
            )
            use_energy = False

    model = build_model(
        cfg.model.arch,
        node_dim=NODE_FEATURE_DIM,
        global_dim=GEOM_GLOBAL_DIM,
        hidden=cfg.model.hidden,
        n_layers=cfg.model.n_layers,
        num_rbf=cfg.model.num_rbf,
        cutoff=cfg.model.cutoff,
        dropout=cfg.model.dropout,
        attention=bool(cfg.model.attention),
        use_geom_node=bool(cfg.model.use_geom_node),
        use_geom_global=bool(cfg.model.use_geom_global),
        energy_head=bool(cfg.model.energy_head),
        ode_steps=int(cfg.model.ode_steps),
        atomic_dim=ATOMIC_DIM,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model parameters: %.2fM", n_params / 1e6)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    warmup_epochs = max(1, min(5, cfg.train.epochs // 10))
    warmup = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.train.epochs - warmup_epochs)
    )
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )
    loss_fn = torch.nn.SmoothL1Loss()

    run_dir = Path(cfg.logging.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = str(OmegaConf.from_cli().get("tag", "best"))
    ckpt = run_dir / f"{tag}.pt"
    best_rmse = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for step, batch in enumerate(train_loader):
            batch = batch.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                if use_energy:
                    out, y_energy, eps = model(batch, return_energy=True)
                    loss_main = loss_fn(out, batch.y)
                    loss_energy = loss_fn(y_energy, batch.y)
                    loss_reg = eps.float().square().mean() if eps.numel() else out.new_zeros(())
                    loss = (
                        loss_main
                        + cfg.train.energy_weight * loss_energy
                        + cfg.train.energy_reg * loss_reg
                    ) / cfg.train.accum_steps
                else:
                    out = model(batch)
                    loss = loss_fn(out, batch.y) / cfg.train.accum_steps
            loss.backward()
            running += float(loss.detach()) * cfg.train.accum_steps
            end_of_epoch = step + 1 == len(train_loader)
            if (step + 1) % cfg.train.accum_steps == 0 or end_of_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        train_loss = running / max(len(train_loader), 1)
        val = evaluate(model, val_loader, scaler, device, amp)
        dt = time.perf_counter() - t0
        log.info(
            "epoch %3d | loss %.4f | val RMSE %.3f MAE %.3f R %.3f R2 %.3f | %.1fs",
            epoch, train_loss, val["rmse"], val["mae"], val["pearson"], val["r2"], dt,
        )

        if val["rmse"] < best_rmse - 1e-4:
            best_rmse = val["rmse"]
            epochs_without_improvement = 0
            torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_container(cfg)}, ckpt)
        else:
            epochs_without_improvement += 1
            if int(cfg.overfit) == 0 and epochs_without_improvement >= cfg.train.patience:
                log.info("Early stopping at epoch %d (best val RMSE %.3f)", epoch, best_rmse)
                break

    log.info("Done. Best val RMSE %.3f. Checkpoint: %s", best_rmse, ckpt)


if __name__ == "__main__":
    main()
