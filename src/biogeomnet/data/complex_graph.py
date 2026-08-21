"""Assemble a complex into a NumPy-based graph record."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biogeomnet.data.features.atomic import build_node_features
from biogeomnet.data.features.geometry import geometric_features
from biogeomnet.data.graph import build_graph
from biogeomnet.data.io import load_complex


def featurize_complex(
    code: str,
    folder: str | Path,
    label: float,
    r_interaction: float = 5.0,
    r_proximity: float = 4.5,
    keep_hydrogens: bool = False,
    compute_geometry: bool = True,
) -> dict[str, np.ndarray]:
    """Load, build the multi-layer graph, and return a record dict."""
    complex_atoms = load_complex(code, folder, keep_hydrogens=keep_hydrogens)
    graph = build_graph(
        complex_atoms,
        r_interaction=r_interaction,
        r_proximity=r_proximity,
    )
    node_features = build_node_features(complex_atoms)

    record: dict[str, np.ndarray] = {
        "x": node_features,
        "pos": graph.pos,
        "z": graph.z,
        "is_ligand": graph.is_ligand,
        "edge_index_covalent": graph.edge_index_covalent,
        "edge_weight_covalent": graph.edge_weight_covalent,
        "edge_index_interaction": graph.edge_index_interaction,
        "edge_index_proximity": graph.edge_index_proximity,
        "y": np.array(label, dtype=np.float32),
    }

    if compute_geometry:
        elements = [atom.element for atom in complex_atoms.atoms]
        geom_node, geom_global, info = geometric_features(graph.pos, elements)
        record["geom_node"] = geom_node
        record["geom_global"] = geom_global
        record["surface_ok"] = np.array(int(info["surface_ok"]), dtype=np.int64)
        record["spectrum_ok"] = np.array(int(info["spectrum_ok"]), dtype=np.int64)

    return record


def save_record(record: dict[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **record)


def load_record(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
