"""Atomic node features for protein-ligand graphs."""

from __future__ import annotations

import numpy as np

from biogeomnet.data.io import ComplexAtoms

# Fixed element vocabulary; anything else maps to the final "other" slot.
ELEMENT_VOCAB: list[str] = [
    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I",
    "Fe", "Zn", "Mg", "Mn", "Ca", "Na", "K", "Cu", "Co", "Ni", "Se",
]
_ELEMENT_INDEX = {e: i for i, e in enumerate(ELEMENT_VOCAB)}
N_ELEMENT = len(ELEMENT_VOCAB) + 1  # + "other"

SCALAR_FEATURES = ["is_ligand", "partial_charge", "aromatic", "degree_norm"]
FEATURE_DIM = N_ELEMENT + len(SCALAR_FEATURES)


def _element_onehot(element: str) -> np.ndarray:
    vec = np.zeros(N_ELEMENT, dtype=np.float32)
    vec[_ELEMENT_INDEX.get(element, N_ELEMENT - 1)] = 1.0
    return vec


def build_node_features(complex_atoms: ComplexAtoms) -> np.ndarray:
    """Return an (N, FEATURE_DIM) float32 array of node features."""
    rows = []
    for a in complex_atoms.atoms:
        onehot = _element_onehot(a.element)
        scalars = np.array(
            [
                1.0 if a.is_ligand else 0.0,
                float(a.partial_charge),
                1.0 if a.aromatic else 0.0,
                float(a.degree) / 4.0,
            ],
            dtype=np.float32,
        )
        rows.append(np.concatenate([onehot, scalars]))
    return np.stack(rows).astype(np.float32)
