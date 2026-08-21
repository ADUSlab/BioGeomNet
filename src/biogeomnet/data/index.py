"""Parsers for PDBbind v2020 index files and the CASF-2016 core set.

PDBbind ships its binding data as fixed-format text tables in the ``index/``
folder of the download. A data row looks like::

    3zzf  2.20  2012   0.40  Ki=400mM      // 3zzf.pdf (2-aminobenzimidazole)

The parser retains the PDB code, resolution, release year and reported pK value.
NMR or unparseable resolution values are stored as ``None``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PDB_CODE_RE = re.compile(r"^[0-9a-zA-Z]{4}$")


@dataclass(frozen=True)
class ComplexRecord:
    """One protein-ligand complex with its binding label and metadata."""

    pdb_code: str
    resolution: float | None
    release_year: int | None
    pk: float


def _parse_resolution(token: str) -> float | None:
    if token.upper() == "NMR":
        return None
    try:
        return float(token)
    except ValueError:
        return None


def parse_index_data(path: str | Path) -> list[ComplexRecord]:
    """Parse valid records from an ``INDEX_*_data.2020`` file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDBbind index file not found: {path}")

    records: list[ComplexRecord] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 4:
            continue
        pdb_code = tokens[0].lower()
        if not PDB_CODE_RE.match(pdb_code):
            continue
        try:
            pk = float(tokens[3])
        except ValueError:
            continue
        try:
            year: int | None = int(tokens[2])
        except ValueError:
            year = None
        records.append(
            ComplexRecord(
                pdb_code=pdb_code,
                resolution=_parse_resolution(tokens[1]),
                release_year=year,
                pk=pk,
            )
        )
    return records


def read_core_set_list(path: str | Path) -> set[str]:
    """Read lowercase PDB codes from a core-set table, list or directory."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"CASF-2016 core list not found: {path}. Point paths.casf_core_list "
            f"at either CoreSet.dat or the CASF-2016 coreset/ directory."
        )

    if path.is_dir():
        codes: set[str] = set()
        for protein_file in path.rglob("*_protein.pdb"):
            code = protein_file.name[: -len("_protein.pdb")].lower()
            if PDB_CODE_RE.match(code):
                codes.add(code)
        if not codes:
            for child in path.iterdir():
                if child.is_dir() and PDB_CODE_RE.match(child.name.lower()):
                    codes.add(child.name.lower())
        return codes

    codes = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        first = line.split()[0].lower()
        if PDB_CODE_RE.match(first):
            codes.add(first)
    return codes
