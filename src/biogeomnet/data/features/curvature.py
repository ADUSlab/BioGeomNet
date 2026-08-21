"""Discrete curvature on the molecular surface, mapped to atoms.

Mean curvature uses the cotangent Laplace-Beltrami operator applied to vertex
positions (Meyer et al. 2003): (M^{-1} L) x gives the mean-curvature normal, whose
half-magnitude is the mean curvature H. Gaussian curvature uses the angle-deficit
estimator K_i = (2*pi - sum of incident angles) / A_i. Per-vertex values are then
mapped onto atoms via nearest surface vertices, giving two scalar geometric
features per atom that augment the node features.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from biogeomnet.data.features.surface import Mesh, cotangent_laplacian


def _triangle_angles(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Return (F, 3) interior angles at vertices (i0, i1, i2) of each triangle."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]

    def _angle(a, b):
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        cos = np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0)
        return np.arccos(cos)

    ang0 = _angle(v1 - v0, v2 - v0)
    ang1 = _angle(v2 - v1, v0 - v1)
    ang2 = _angle(v0 - v2, v1 - v2)
    return np.stack([ang0, ang1, ang2], axis=1)


def vertex_curvatures(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_curvature, gaussian_curvature) per vertex."""
    vertices, faces = mesh.vertices, mesh.faces
    L, mass = cotangent_laplacian(mesh)

    # Mean curvature: half the norm of the Laplace-Beltrami of the coordinates.
    lap_x = (L @ vertices) / mass[:, None]
    mean_curv = 0.5 * np.linalg.norm(lap_x, axis=1)

    # Gaussian curvature via angle deficit.
    angles = _triangle_angles(vertices, faces)
    angle_sum = np.zeros(vertices.shape[0])
    for k in range(3):
        np.add.at(angle_sum, faces[:, k], angles[:, k])
    gauss_curv = (2.0 * np.pi - angle_sum) / mass

    mean_curv = np.nan_to_num(mean_curv, nan=0.0, posinf=0.0, neginf=0.0)
    gauss_curv = np.nan_to_num(gauss_curv, nan=0.0, posinf=0.0, neginf=0.0)
    return mean_curv, gauss_curv


def map_to_atoms(
    coords: np.ndarray,
    mesh: Mesh,
    vertex_values: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """Map per-vertex values to atoms by averaging the k nearest surface vertices."""
    tree = cKDTree(mesh.vertices)
    k = min(k, mesh.n_vertices)
    _dist, idx = tree.query(coords, k=k)
    if k == 1:
        return vertex_values[idx]
    return vertex_values[idx].mean(axis=1)


def atom_curvature_features(
    coords: np.ndarray,
    elements: list[str],
) -> tuple[np.ndarray, dict]:
    """Compute per-atom mean and Gaussian curvature features."""
    from biogeomnet.data.features.surface import gaussian_surface

    n = coords.shape[0]
    info = {"surface_ok": False, "n_vertices": 0}
    mesh = gaussian_surface(coords, elements)
    if mesh is None:
        return np.zeros((n, 2), dtype=np.float32), info

    mean_curv, gauss_curv = vertex_curvatures(mesh)
    a_mean = map_to_atoms(coords, mesh, mean_curv)
    a_gauss = map_to_atoms(coords, mesh, gauss_curv)
    feat = np.stack([_signed_log(a_mean), _signed_log(a_gauss)], axis=1)
    info.update(surface_ok=True, n_vertices=mesh.n_vertices)
    return feat.astype(np.float32), info


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))
