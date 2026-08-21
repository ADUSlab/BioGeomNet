"""Dataset loading and feature standardisation.

Each processed ``.npz`` record becomes a PyG ``Data`` object with:

* ``x``         : node features = atomic (25) concatenated with geom_node (5) = 30
* ``pos``       : (N, 3) atom coordinates (used by the equivariant layers)
* ``edge_index``: all three edge layers merged, with ``edge_type`` in {0,1,2}
                  (0 covalent, 1 interaction, 2 proximity) and ``edge_weight``
* ``u``         : (1, 43) graph-level geometric/topological descriptor
* ``y``         : (1,) standardised binding label (pK)

The standardiser is fitted on the training split and subsequently reused for
validation and test data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from biogeomnet.data.complex_graph import load_record
from biogeomnet.data.features.atomic import FEATURE_DIM, N_ELEMENT
from biogeomnet.data.features.geometry import GEOM_GLOBAL_DIM, GEOM_NODE_DIM

# atomic block: [onehot(N_ELEMENT), is_ligand, partial_charge, aromatic, degree_norm]
_PARTIAL_CHARGE = N_ELEMENT + 1
_DEGREE_NORM = N_ELEMENT + 3
_GEOM_COLS = list(range(FEATURE_DIM, FEATURE_DIM + GEOM_NODE_DIM))
NODE_CONT_COLS = [_PARTIAL_CHARGE, _DEGREE_NORM] + _GEOM_COLS
NODE_FEATURE_DIM = FEATURE_DIM + GEOM_NODE_DIM


def _node_matrix(rec: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate atomic features and geom_node into one (N, 30) matrix."""
    x = rec["x"]
    geom = rec.get("geom_node")
    if geom is None:
        geom = np.zeros((x.shape[0], GEOM_NODE_DIM), dtype=np.float32)
    return np.concatenate([x, geom], axis=1).astype(np.float32)


@dataclass
class Standardizer:
    node_mean: np.ndarray
    node_std: np.ndarray
    global_mean: np.ndarray
    global_std: np.ndarray
    y_mean: float
    y_std: float

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            node_mean=self.node_mean, node_std=self.node_std,
            global_mean=self.global_mean, global_std=self.global_std,
            y_mean=np.array(self.y_mean), y_std=np.array(self.y_std),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Standardizer":
        with np.load(path) as data:
            return cls(
                node_mean=data["node_mean"],
                node_std=data["node_std"],
                global_mean=data["global_mean"],
                global_std=data["global_std"],
                y_mean=float(data["y_mean"]),
                y_std=float(data["y_std"]),
            )

    def apply_node(self, node: np.ndarray) -> np.ndarray:
        node = node.copy()
        node[:, NODE_CONT_COLS] = (node[:, NODE_CONT_COLS] - self.node_mean) / self.node_std
        return node

    def apply_global(self, u: np.ndarray) -> np.ndarray:
        return (u - self.global_mean) / self.global_std

    def encode_y(self, y: float) -> float:
        return (y - self.y_mean) / self.y_std

    def decode_y(self, y: np.ndarray | torch.Tensor):
        return y * self.y_std + self.y_mean


def fit_standardizer(codes: list[str], processed_root: str | Path) -> Standardizer:
    """Fit means/stds over the training codes using a streaming accumulator."""
    processed_root = Path(processed_root)
    n_cont = len(NODE_CONT_COLS)
    s_node = np.zeros(n_cont)
    s_node2 = np.zeros(n_cont)
    n_node = 0
    s_glob = np.zeros(GEOM_GLOBAL_DIM)
    s_glob2 = np.zeros(GEOM_GLOBAL_DIM)
    n_glob = 0
    ys: list[float] = []

    for code in codes:
        path = processed_root / f"{code}.npz"
        if not path.is_file():
            continue
        rec = load_record(path)
        node = _node_matrix(rec)[:, NODE_CONT_COLS]
        s_node += node.sum(axis=0)
        s_node2 += (node**2).sum(axis=0)
        n_node += node.shape[0]
        u = rec.get("geom_global", np.zeros(GEOM_GLOBAL_DIM, dtype=np.float32))
        s_glob += u
        s_glob2 += u**2
        n_glob += 1
        ys.append(float(rec["y"]))

    if not ys or n_node == 0 or n_glob == 0:
        raise ValueError("No processed training records were found")

    node_mean = s_node / n_node
    node_std = np.sqrt(np.maximum(s_node2 / n_node - node_mean**2, 1e-8))
    global_mean = s_glob / n_glob
    global_std = np.sqrt(np.maximum(s_glob2 / n_glob - global_mean**2, 1e-8))
    ys_arr = np.array(ys, dtype=np.float64)
    return Standardizer(
        node_mean=node_mean.astype(np.float32),
        node_std=node_std.astype(np.float32),
        global_mean=global_mean.astype(np.float32),
        global_std=global_std.astype(np.float32),
        y_mean=float(ys_arr.mean()),
        y_std=float(ys_arr.std() + 1e-8),
    )


def record_to_data(rec: dict[str, np.ndarray], standardizer: Standardizer | None):
    """Convert a record dict to a PyG Data object."""
    from torch_geometric.data import Data

    node = _node_matrix(rec)
    u = rec.get("geom_global", np.zeros(GEOM_GLOBAL_DIM, dtype=np.float32)).astype(np.float32)
    y = float(rec["y"])
    if standardizer is not None:
        node = standardizer.apply_node(node)
        u = standardizer.apply_global(u)
        y = standardizer.encode_y(y)

    cov = rec["edge_index_covalent"]
    inter = rec["edge_index_interaction"]
    prox = rec["edge_index_proximity"]
    cov_w = rec["edge_weight_covalent"]
    edge_index = np.concatenate([cov, inter, prox], axis=1)
    edge_type = np.concatenate([
        np.zeros(cov.shape[1], dtype=np.int64),
        np.ones(inter.shape[1], dtype=np.int64),
        np.full(prox.shape[1], 2, dtype=np.int64),
    ])
    edge_weight = np.concatenate([
        cov_w,
        np.ones(inter.shape[1], dtype=np.float32),
        np.ones(prox.shape[1], dtype=np.float32),
    ]).astype(np.float32)

    return Data(
        x=torch.from_numpy(node),
        pos=torch.from_numpy(rec["pos"].astype(np.float32)),
        edge_index=torch.from_numpy(edge_index),
        edge_type=torch.from_numpy(edge_type),
        edge_weight=torch.from_numpy(edge_weight),
        u=torch.from_numpy(u).unsqueeze(0),
        y=torch.tensor([y], dtype=torch.float32),
        is_ligand=torch.from_numpy(rec["is_ligand"]),
    )


class BioGeomDataset(Dataset):
    """Lazily loads processed records for a list of codes."""

    def __init__(
        self,
        codes: list[str],
        processed_root: str | Path,
        standardizer: Standardizer | None,
    ):
        self.processed_root = Path(processed_root)
        self.codes = [c for c in codes if (self.processed_root / f"{c}.npz").is_file()]
        self.standardizer = standardizer

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, idx: int):
        rec = load_record(self.processed_root / f"{self.codes[idx]}.npz")
        return record_to_data(rec, self.standardizer)


def read_split(splits_root: str | Path, name: str) -> list[str]:
    text = (Path(splits_root) / f"{name}.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]
