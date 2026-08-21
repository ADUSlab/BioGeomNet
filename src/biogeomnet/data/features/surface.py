"""Gaussian molecular surfaces and the discrete Laplace-Beltrami operator.

The molecular density is represented as a sum of atom-centred Gaussians,

    rho(x) = sum_i exp( -||x - r_i||^2 / (2 sigma_i^2) ),

and triangulated at a fixed level with marching cubes. The module also provides
the cotangent stiffness matrix and lumped barycentric vertex masses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

# Bondi van der Waals radii (angstrom); controls per-atom Gaussian width.
VDW_RADII: dict[str, float] = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "Cl": 1.75, "Br": 1.85, "I": 1.98, "Se": 1.90,
    "Fe": 1.56, "Zn": 1.39, "Mg": 1.73, "Mn": 1.61, "Ca": 1.95,
    "Na": 2.27, "K": 2.75, "Cu": 1.40, "Co": 1.52, "Ni": 1.63,
}
DEFAULT_VDW = 1.70


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])


def gaussian_surface(
    coords: np.ndarray,
    elements: list[str],
    sigma_scale: float = 0.7,
    iso: float = 1.0,
    spacing: float = 0.8,
    padding: float = 3.0,
    max_voxels: int = 96,
    cutoff_sigmas: float = 3.0,
) -> Mesh | None:
    """Build a Gaussian molecular surface mesh. Returns None if it degenerates."""
    from skimage import measure

    coords = np.asarray(coords, dtype=np.float64)
    sigmas = np.array(
        [VDW_RADII.get(e, DEFAULT_VDW) * sigma_scale for e in elements], dtype=np.float64
    )

    lo = coords.min(axis=0) - padding
    hi = coords.max(axis=0) + padding
    dims = np.ceil((hi - lo) / spacing).astype(int)
    dims = np.clip(dims, 8, max_voxels)
    eff_spacing = (hi - lo) / np.maximum(dims - 1, 1)

    volume = np.zeros(tuple(dims), dtype=np.float32)

    inv_two_sigma2 = 1.0 / (2.0 * sigmas**2)
    for r, s, inv in zip(coords, sigmas, inv_two_sigma2):
        reach = cutoff_sigmas * s
        i0 = np.floor((r - reach - lo) / eff_spacing).astype(int)
        i1 = np.ceil((r + reach - lo) / eff_spacing).astype(int)
        i0 = np.clip(i0, 0, dims - 1)
        i1 = np.clip(i1, 0, dims - 1)
        if np.any(i1 < i0):
            continue
        gx = lo[0] + eff_spacing[0] * np.arange(i0[0], i1[0] + 1)
        gy = lo[1] + eff_spacing[1] * np.arange(i0[1], i1[1] + 1)
        gz = lo[2] + eff_spacing[2] * np.arange(i0[2], i1[2] + 1)
        dx2 = (gx - r[0])[:, None, None] ** 2
        dy2 = (gy - r[1])[None, :, None] ** 2
        dz2 = (gz - r[2])[None, None, :] ** 2
        contrib = np.exp(-(dx2 + dy2 + dz2) * inv)
        volume[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1] += contrib.astype(np.float32)

    vmax = float(volume.max())
    if vmax < iso:
        return None
    try:
        verts, faces, _normals, _vals = measure.marching_cubes(
            volume, level=iso, spacing=tuple(eff_spacing)
        )
    except (ValueError, RuntimeError):
        return None
    if verts.shape[0] < 4 or faces.shape[0] < 4:
        return None

    verts = verts + lo
    return Mesh(vertices=verts.astype(np.float64), faces=faces.astype(np.int64))


def cotangent_laplacian(mesh: Mesh) -> tuple[sp.csr_matrix, np.ndarray]:
    """Return (L, mass) where L is the cotangent stiffness matrix (V x V, sparse)
    and mass is the lumped barycentric vertex area vector (V,).

    Convention: L is positive-semidefinite with L = D - W (graph-Laplacian sign),
    so the Laplace-Beltrami operator is M^{-1} L.
    """
    vertices = mesh.vertices
    faces = mesh.faces
    n_vertices = vertices.shape[0]

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]

    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    area = np.maximum(area, 1e-12)

    # Cotangents of the angles opposite each edge.
    def _cot(a, b):
        dot = np.einsum("ij,ij->i", a, b)
        crs = np.linalg.norm(np.cross(a, b), axis=1)
        return dot / np.maximum(crs, 1e-12)

    cot0 = _cot(v1 - v0, v2 - v0)  # angle at v0, opposite edge (v1,v2)
    cot1 = _cot(v2 - v1, v0 - v1)  # angle at v1, opposite edge (v2,v0)
    cot2 = _cot(v0 - v2, v1 - v2)  # angle at v2, opposite edge (v0,v1)

    # Off-diagonal weights w_ij = 0.5 * cot(angle opposite edge ij).
    I = np.concatenate([i1, i2, i2, i0, i0, i1])
    J = np.concatenate([i2, i1, i0, i2, i1, i0])
    Wv = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    W = sp.coo_matrix((Wv, (I, J)), shape=(n_vertices, n_vertices)).tocsr()
    W = 0.5 * (W + W.T)  # symmetrise

    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg) - W

    # Lumped (barycentric) mass: each triangle contributes area/3 to each vertex.
    mass = np.zeros(n_vertices)
    np.add.at(mass, i0, area / 3.0)
    np.add.at(mass, i1, area / 3.0)
    np.add.at(mass, i2, area / 3.0)
    mass = np.maximum(mass, 1e-12)
    return L.tocsr(), mass
