"""Construct covalent, interfacial and spatial edge layers.

Ligand covalent bonds are read from RDKit; pocket covalent bonds are inferred
from interatomic distances and covalent radii. Interfacial edges connect ligand
and pocket atoms, while proximity edges connect non-bonded atom pairs. Each
undirected edge is stored in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from biogeomnet.data.io import COVALENT_RADII, DEFAULT_COVALENT_RADIUS, ComplexAtoms


@dataclass
class MultiLayerGraph:
    code: str
    pos: np.ndarray
    z: np.ndarray
    is_ligand: np.ndarray
    edge_index_covalent: np.ndarray
    edge_weight_covalent: np.ndarray
    edge_index_interaction: np.ndarray
    edge_index_proximity: np.ndarray

    def summary(self) -> dict[str, int]:
        return {
            "atoms": int(self.pos.shape[0]),
            "ligand_atoms": int(self.is_ligand.sum()),
            "covalent_edges": int(self.edge_index_covalent.shape[1]),
            "interaction_edges": int(self.edge_index_interaction.shape[1]),
            "proximity_edges": int(self.edge_index_proximity.shape[1]),
        }


def _undirected(pairs: np.ndarray) -> np.ndarray:
    """Given (E, 2) directed pairs, return (2, 2E) undirected edge_index."""
    if pairs.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    both = np.vstack([pairs, pairs[:, ::-1]])
    return both.T.astype(np.int64)


def _covalent_edges(ca: ComplexAtoms, tol: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    coords = ca.coords
    radii = np.array(
        [COVALENT_RADII.get(a.element, DEFAULT_COVALENT_RADIUS) for a in ca.atoms],
        dtype=np.float32,
    )

    lig_pairs = []
    lig_orders = []
    for i, j, order in ca.ligand_bonds:
        lig_pairs.append((i, j))
        lig_orders.append(order)

    pocket_pairs = []
    if ca.pocket_idx.size > 1:
        p_coords = coords[ca.pocket_idx]
        max_r = float(radii.max()) * 2 + tol
        tree = cKDTree(p_coords)
        for a_local, b_local in tree.query_pairs(r=max_r):
            ia, ib = int(ca.pocket_idx[a_local]), int(ca.pocket_idx[b_local])
            d = float(np.linalg.norm(coords[ia] - coords[ib]))
            if d < radii[ia] + radii[ib] + tol and d > 0.4:
                pocket_pairs.append((ia, ib))

    all_pairs = lig_pairs + pocket_pairs
    all_orders = lig_orders + [1.0] * len(pocket_pairs)
    if not all_pairs:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    pairs = np.array(all_pairs, dtype=np.int64)
    edge_index = _undirected(pairs)
    edge_weight = np.array(all_orders + all_orders, dtype=np.float32)
    deg = np.zeros(len(ca.atoms), dtype=int)
    for i, j in pairs:
        deg[i] += 1
        deg[j] += 1
    for idx, a in enumerate(ca.atoms):
        a.degree = int(deg[idx])
    return edge_index, edge_weight


def _interaction_edges(ca: ComplexAtoms, r: float) -> np.ndarray:
    if ca.ligand_idx.size == 0 or ca.pocket_idx.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    coords = ca.coords
    lig_tree = cKDTree(coords[ca.ligand_idx])
    pocket_tree = cKDTree(coords[ca.pocket_idx])
    pairs = []
    for li, plist in enumerate(lig_tree.query_ball_tree(pocket_tree, r=r)):
        gi = int(ca.ligand_idx[li])
        for pj in plist:
            pairs.append((gi, int(ca.pocket_idx[pj])))
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    return _undirected(np.asarray(pairs, dtype=np.int64))


def _proximity_edges(ca: ComplexAtoms, r: float, covalent_set: set[tuple[int, int]]) -> np.ndarray:
    coords = ca.coords
    tree = cKDTree(coords)
    pairs = []
    for i, j in tree.query_pairs(r=r):
        key = (i, j) if i < j else (j, i)
        if key not in covalent_set:
            pairs.append((i, j))
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    return _undirected(np.asarray(pairs, dtype=np.int64))


def build_graph(
    ca: ComplexAtoms,
    r_interaction: float = 5.0,
    r_proximity: float = 4.5,
) -> MultiLayerGraph:
    """Construct the three-layer graph from a loaded complex."""
    cov_index, cov_weight = _covalent_edges(ca)

    covalent_set: set[tuple[int, int]] = set()
    for k in range(cov_index.shape[1]):
        i, j = int(cov_index[0, k]), int(cov_index[1, k])
        covalent_set.add((i, j) if i < j else (j, i))

    inter_index = _interaction_edges(ca, r_interaction)
    prox_index = _proximity_edges(ca, r_proximity, covalent_set)

    z = np.array([a.atomic_number for a in ca.atoms], dtype=np.int64)
    is_lig = np.array([a.is_ligand for a in ca.atoms], dtype=bool)

    return MultiLayerGraph(
        code=ca.code,
        pos=ca.coords,
        z=z,
        is_ligand=is_lig,
        edge_index_covalent=cov_index,
        edge_weight_covalent=cov_weight,
        edge_index_interaction=inter_index,
        edge_index_proximity=prox_index,
    )
