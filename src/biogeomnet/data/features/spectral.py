"""Laplace-Beltrami spectral descriptors of the molecular surface.

Two complementary descriptors are produced from the generalized eigenproblem
L phi = lambda M phi, where (L, M) are the cotangent stiffness and lumped mass:

* a global "shape-DNA" spectrum (Reuter et al. 2006): the first ``k`` non-zero
  eigenvalues, area-normalised so it is comparable across complexes of different
  size. This is a graph-level descriptor.
* a per-vertex Heat Kernel Signature (HKS, Sun et al. 2009) sampled at several
  time scales, mapped onto atoms as multiscale geometric node features.

An eigensolver failure is reported to the caller as ``None``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from biogeomnet.data.features.surface import Mesh, cotangent_laplacian


def _generalized_spectrum(L: sp.csr_matrix, mass: np.ndarray, k: int):
    """Return (eigenvalues, eigenvectors) of L phi = lambda M phi, smallest k+1.

    Solved via the symmetric normalised operator S = M^{-1/2} L M^{-1/2}, whose
    eigenvalues equal the generalized ones and whose eigenvectors v relate to phi
    by phi = M^{-1/2} v.
    """
    n = L.shape[0]
    k = min(k, max(1, n - 2))
    m_inv_sqrt = 1.0 / np.sqrt(mass)
    D = sp.diags(m_inv_sqrt)
    S = (D @ L @ D).tocsc()
    S = 0.5 * (S + S.T)  # enforce symmetry numerically

    vals, vecs = spla.eigsh(S, k=k + 1, sigma=-1e-6, which="LM")
    order = np.argsort(vals)
    vals = np.maximum(vals[order], 0.0)
    vecs = vecs[:, order]
    phi = m_inv_sqrt[:, None] * vecs  # back to generalized eigenvectors
    return vals, phi


def spectral_features(
    mesh: Mesh,
    k: int = 16,
    hks_times: tuple[float, ...] = (0.1, 1.0, 10.0),
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (spectrum (k,), hks_per_vertex (V, len(hks_times))) or None on failure."""
    try:
        L, mass = cotangent_laplacian(mesh)
        vals, phi = _generalized_spectrum(L, mass, k)
    except Exception:  # noqa: BLE001  (eigensolver instability -> caller uses zeros)
        return None

    # Drop the (near-)zero eigenvalue; area-normalise the rest (Weyl scaling).
    area = float(mass.sum())
    nonzero = vals[1:]
    spectrum = np.zeros(k, dtype=np.float64)
    take = min(k, nonzero.shape[0])
    spectrum[:take] = nonzero[:take] * area

    # Heat kernel signature per vertex at the requested time scales.
    lam = vals[1:]
    psi = phi[:, 1:]
    hks = np.zeros((mesh.n_vertices, len(hks_times)), dtype=np.float64)
    for ti, t in enumerate(hks_times):
        weights = np.exp(-lam * t)
        hks[:, ti] = (psi**2) @ weights
    # Normalise HKS per time scale so scales are comparable.
    denom = hks.sum(axis=0, keepdims=True)
    denom[denom == 0] = 1.0
    hks = hks / denom * mesh.n_vertices

    return spectrum.astype(np.float32), hks.astype(np.float32)
