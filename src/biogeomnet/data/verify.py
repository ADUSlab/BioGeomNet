"""Check PDBbind structure files against an indexed set of complexes.

PDBbind stores each complex in a folder named by its PDB code, containing::

    {code}/{code}_protein.pdb
    {code}/{code}_ligand.mol2
    {code}/{code}_ligand.sdf
    {code}/{code}_pocket.pdb

The archive layout differs between PDBbind releases, so complex directories are
located recursively from their ``*_protein.pdb`` files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REQUIRED_SUFFIXES = ("_protein.pdb", "_ligand.sdf")
OPTIONAL_SUFFIXES = ("_ligand.mol2", "_pocket.pdb")


@dataclass
class VerificationResult:
    found: dict[str, Path]
    missing_folder: list[str]
    missing_required: list[str]


def index_complex_folders(raw_root: str | Path) -> dict[str, Path]:
    """Map pdb_code -> folder by scanning raw_root for ``{code}_protein.pdb``."""
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw_root does not exist: {raw_root}")

    folders: dict[str, Path] = {}
    for protein_file in raw_root.rglob("*_protein.pdb"):
        code = protein_file.name[: -len("_protein.pdb")].lower()
        if len(code) == 4:
            folders[code] = protein_file.parent
    return folders


def verify(raw_root: str | Path, pdb_codes: list[str]) -> VerificationResult:
    """Check that each requested PDB code has a folder with the required files."""
    folders = index_complex_folders(raw_root)
    found: dict[str, Path] = {}
    missing_folder: list[str] = []
    missing_required: list[str] = []

    for code in pdb_codes:
        folder = folders.get(code)
        if folder is None:
            missing_folder.append(code)
            continue
        ok = all((folder / f"{code}{suf}").is_file() for suf in REQUIRED_SUFFIXES)
        if ok:
            found[code] = folder
        else:
            missing_required.append(code)

    return VerificationResult(
        found=found,
        missing_folder=missing_folder,
        missing_required=missing_required,
    )
