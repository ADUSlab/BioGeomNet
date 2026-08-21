"""Read protein-pocket and ligand structures into an atom representation.

Ligands are parsed with RDKit to retain bond orders and compute Gasteiger
charges. Pocket coordinates and residue names are read with Biopython.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Covalent radii in angstrom (Cordero et al. 2008), used to infer protein bonds.
COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07,
    "F": 0.57, "Cl": 1.02, "Br": 1.20, "I": 1.39, "Se": 1.20,
    "Fe": 1.32, "Zn": 1.22, "Mg": 1.41, "Mn": 1.39, "Ca": 1.76,
    "Na": 1.66, "K": 2.03, "Cu": 1.32, "Co": 1.26, "Ni": 1.24,
}
DEFAULT_COVALENT_RADIUS = 0.77


@dataclass
class Atom:
    element: str
    atomic_number: int
    coord: np.ndarray
    is_ligand: bool
    partial_charge: float = 0.0
    aromatic: bool = False
    degree: int = 0
    res_name: str = ""


@dataclass
class ComplexAtoms:
    code: str
    atoms: list[Atom]
    ligand_bonds: list[tuple[int, int, float]] = field(default_factory=list)
    ligand_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    pocket_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    @property
    def coords(self) -> np.ndarray:
        return np.stack([a.coord for a in self.atoms]).astype(np.float32)


def _element_from_symbol(symbol: str) -> str:
    s = symbol.strip()
    if not s:
        return "X"
    return s[0].upper() + s[1:].lower() if len(s) > 1 else s.upper()


def read_ligand(sdf_path: str | Path, keep_hydrogens: bool = False):
    """Return (atoms, bonds) for the ligand. bonds is list of (i, j, order)."""
    from rdkit import Chem

    sdf_path = Path(sdf_path)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=not keep_hydrogens, sanitize=True)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        # Some PDBbind ligands require relaxed parsing before sanitisation.
        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=not keep_hydrogens, sanitize=False)
        mol = next((m for m in supplier if m is not None), None)
        if mol is None:
            raise ValueError(f"RDKit could not read ligand: {sdf_path}")
        try:
            Chem.SanitizeMol(mol)
        except Exception:  # noqa: BLE001
            warnings.warn(f"Partial sanitisation for {sdf_path.name}", stacklevel=2)

    try:
        from rdkit.Chem import rdPartialCharges
        rdPartialCharges.ComputeGasteigerCharges(mol)
        has_charges = True
    except Exception:  # noqa: BLE001
        has_charges = False

    conf = mol.GetConformer()
    atoms: list[Atom] = []
    for a in mol.GetAtoms():
        pos = conf.GetAtomPosition(a.GetIdx())
        charge = 0.0
        if has_charges:
            try:
                charge = float(a.GetDoubleProp("_GasteigerCharge"))
                if not np.isfinite(charge):
                    charge = 0.0
            except KeyError:
                charge = 0.0
        atoms.append(
            Atom(
                element=a.GetSymbol(),
                atomic_number=a.GetAtomicNum(),
                coord=np.array([pos.x, pos.y, pos.z], dtype=np.float32),
                is_ligand=True,
                partial_charge=charge,
                aromatic=a.GetIsAromatic(),
            )
        )

    bonds: list[tuple[int, int, float]] = []
    for b in mol.GetBonds():
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), float(b.GetBondTypeAsDouble())))
    return atoms, bonds


def read_pocket(pocket_path: str | Path, keep_hydrogens: bool = False) -> list[Atom]:
    """Read pocket protein atoms from a PDB file via Biopython."""
    from Bio.PDB import PDBParser

    pocket_path = Path(pocket_path)
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pocket", str(pocket_path))

    atoms: list[Atom] = []
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    element = _element_from_symbol(atom.element or atom.get_name())
                    if element == "H" and not keep_hydrogens:
                        continue
                    z = _atomic_number(element)
                    atoms.append(
                        Atom(
                            element=element,
                            atomic_number=z,
                            coord=np.asarray(atom.get_coord(), dtype=np.float32),
                            is_ligand=False,
                            res_name=residue.get_resname().strip(),
                        )
                    )
        break  # first model only
    return atoms


_PTABLE = None


def _atomic_number(element: str) -> int:
    global _PTABLE
    if _PTABLE is None:
        from rdkit import Chem
        _PTABLE = Chem.GetPeriodicTable()
    try:
        return _PTABLE.GetAtomicNumber(element)
    except Exception:  # noqa: BLE001
        return 0


def load_complex(
    code: str,
    folder: str | Path,
    keep_hydrogens: bool = False,
) -> ComplexAtoms:
    """Load one complex folder into a ComplexAtoms object (ligand + pocket)."""
    folder = Path(folder)
    lig_sdf = folder / f"{code}_ligand.sdf"
    pocket_pdb = folder / f"{code}_pocket.pdb"
    if not lig_sdf.is_file():
        raise FileNotFoundError(lig_sdf)
    if not pocket_pdb.is_file():
        raise FileNotFoundError(pocket_pdb)

    lig_atoms, lig_bonds = read_ligand(lig_sdf, keep_hydrogens=keep_hydrogens)
    pocket_atoms = read_pocket(pocket_pdb, keep_hydrogens=keep_hydrogens)

    atoms = lig_atoms + pocket_atoms
    n_lig = len(lig_atoms)
    ligand_idx = np.arange(0, n_lig, dtype=int)
    pocket_idx = np.arange(n_lig, len(atoms), dtype=int)

    return ComplexAtoms(
        code=code,
        atoms=atoms,
        ligand_bonds=lig_bonds,
        ligand_idx=ligand_idx,
        pocket_idx=pocket_idx,
    )
