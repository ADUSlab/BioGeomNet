"""Checkpoint loading and prediction utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from biogeomnet.data.dataset import GEOM_GLOBAL_DIM, NODE_FEATURE_DIM, Standardizer
from biogeomnet.data.features.atomic import FEATURE_DIM as ATOMIC_DIM
from biogeomnet.models import build_model


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    """Load a model and its architecture settings from a training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = OmegaConf.create(checkpoint["cfg"]).model
    model = build_model(
        model_cfg.get("arch", "egnn"),
        node_dim=NODE_FEATURE_DIM,
        global_dim=GEOM_GLOBAL_DIM,
        hidden=int(model_cfg.hidden),
        n_layers=int(model_cfg.n_layers),
        num_rbf=int(model_cfg.num_rbf),
        cutoff=float(model_cfg.cutoff),
        dropout=0.0,
        attention=bool(model_cfg.get("attention", False)),
        use_geom_node=bool(model_cfg.get("use_geom_node", True)),
        use_geom_global=bool(model_cfg.get("use_geom_global", True)),
        energy_head=bool(model_cfg.get("energy_head", False)),
        ode_steps=int(model_cfg.get("ode_steps", 6)),
        atomic_dim=ATOMIC_DIM,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.no_grad()
def predict_checkpoint(
    checkpoint_path: str | Path,
    loader,
    standardizer: Standardizer,
    device: torch.device,
    amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and targets on the original pK scale."""
    model = load_checkpoint_model(checkpoint_path, device)
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp,
        ):
            output = model(batch)
        predictions.append(standardizer.decode_y(output.float().cpu().numpy()))
        targets.append(standardizer.decode_y(batch.y.float().cpu().numpy()))

    if not predictions:
        raise ValueError("Cannot evaluate an empty dataset")
    return np.concatenate(predictions), np.concatenate(targets)
