"""Assemble node- and graph-level geometric descriptors.

Per-atom (node) geometric features, concatenated as ``geom_node`` (N, 5):
    [signed-log mean curvature, signed-log Gaussian curvature, HKS@t0, t1, t2]

Graph-level geometric/topological descriptor, ``geom_global`` (K,):
    [shape-DNA spectrum (16), persistence summary (27)]

The curvature and spectral calculations share one molecular-surface mesh.
Persistent homology is computed directly from atomic coordinates.
"""

from __future__ import annotations

import numpy as np

from biogeomnet.data.features.curvature import map_to_atoms, vertex_curvatures
from biogeomnet.data.features.spectral import spectral_features
from biogeomnet.data.features.surface import gaussian_surface
from biogeomnet.data.features.topology import persistence_features, topology_feature_dim

SPECTRUM_K = 16
HKS_TIMES = (0.1, 1.0, 10.0)
GEOM_NODE_DIM = 2 + len(HKS_TIMES)
GEOM_GLOBAL_DIM = SPECTRUM_K + topology_feature_dim()


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def geometric_features(
    coords: np.ndarray,
    elements: list[str],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (geom_node (N, GEOM_NODE_DIM), geom_global (GEOM_GLOBAL_DIM,), info)."""
    n = coords.shape[0]
    geom_node = np.zeros((n, GEOM_NODE_DIM), dtype=np.float32)
    spectrum = np.zeros(SPECTRUM_K, dtype=np.float32)
    info = {"surface_ok": False, "spectrum_ok": False, "n_vertices": 0}

    mesh = gaussian_surface(coords, elements)
    if mesh is not None:
        info["surface_ok"] = True
        info["n_vertices"] = mesh.n_vertices

        mean_curv, gauss_curv = vertex_curvatures(mesh)
        geom_node[:, 0] = _signed_log(map_to_atoms(coords, mesh, mean_curv))
        geom_node[:, 1] = _signed_log(map_to_atoms(coords, mesh, gauss_curv))

        spec = spectral_features(mesh, k=SPECTRUM_K, hks_times=HKS_TIMES)
        if spec is not None:
            spectrum, hks_vertex = spec
            info["spectrum_ok"] = True
            for ti in range(len(HKS_TIMES)):
                geom_node[:, 2 + ti] = map_to_atoms(coords, mesh, hks_vertex[:, ti])

    topo = persistence_features(coords)
    geom_global = np.concatenate([spectrum, topo]).astype(np.float32)
    return geom_node, geom_global, info
