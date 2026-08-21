"""Model factory."""

from biogeomnet.models.egnn import BioGeomNet
from biogeomnet.models.hamiltonian import HamiltonianNet
from biogeomnet.models.painn import PaiNNNet


def build_model(arch: str, **kwargs):
    """Return a model instance for arch in {'egnn', 'painn', 'hnn'}."""
    arch = (arch or "egnn").lower()
    if arch == "egnn":
        return BioGeomNet(**kwargs)
    if arch == "painn":
        return PaiNNNet(**kwargs)
    if arch == "hnn":
        return HamiltonianNet(**kwargs)
    raise ValueError(f"Unknown arch: {arch!r} (expected 'egnn', 'painn', or 'hnn')")
