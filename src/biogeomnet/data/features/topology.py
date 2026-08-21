"""Persistent-homology descriptors of the atomic point cloud.

An alpha complex over the 3D atom coordinates gives a filtration whose homology
captures connected components (H0), loops/channels (H1), and enclosed voids
(H2). Each persistence diagram is summarised by interval counts, persistence
statistics and a Betti curve evaluated at fixed filtration radii.
"""

from __future__ import annotations

import numpy as np

# Alpha-complex filtration values are squared radii; these values are in angstroms.
_BETTI_RADII = (1.0, 2.0, 3.0, 4.0, 6.0)
_MAX_DIM = 2
_STATS_PER_DIM = 4  # count, total, max, mean


def topology_feature_dim() -> int:
    return (_MAX_DIM + 1) * (_STATS_PER_DIM + len(_BETTI_RADII))


def persistence_features(coords: np.ndarray) -> np.ndarray:
    """Return a fixed-length topological descriptor for the point cloud."""
    dim = topology_feature_dim()
    out = np.zeros(dim, dtype=np.float64)
    if coords.shape[0] < 4:
        return out.astype(np.float32)

    try:
        import gudhi

        alpha = gudhi.AlphaComplex(points=coords.astype(np.float64))
        st = alpha.create_simplex_tree()
        st.compute_persistence(persistence_dim_max=True)
    except Exception:  # noqa: BLE001
        return out.astype(np.float32)

    # GUDHI alpha filtration values are squared radii; convert to radii.
    block = _STATS_PER_DIM + len(_BETTI_RADII)
    for d in range(_MAX_DIM + 1):
        intervals = st.persistence_intervals_in_dimension(d)
        base = d * block
        if intervals.size == 0:
            continue
        births = np.sqrt(np.clip(intervals[:, 0], 0, None))
        deaths_raw = intervals[:, 1]
        finite = np.isfinite(deaths_raw)
        deaths = np.where(finite, np.sqrt(np.clip(deaths_raw, 0, None)), np.inf)
        pers = deaths - births
        finite_pers = pers[np.isfinite(pers)]

        out[base] = float(intervals.shape[0])
        if finite_pers.size:
            out[base + 1] = float(finite_pers.sum())
            out[base + 2] = float(finite_pers.max())
            out[base + 3] = float(finite_pers.mean())

        # Betti curve: number of intervals alive at each radius.
        for ri, r in enumerate(_BETTI_RADII):
            alive = (births <= r) & (deaths > r)
            out[base + _STATS_PER_DIM + ri] = float(np.count_nonzero(alive))

    return out.astype(np.float32)
