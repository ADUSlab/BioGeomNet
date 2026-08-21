"""Construct train, validation and CASF-2016 test splits.

CASF-2016 core complexes are excluded from the model-development pool. The
remaining records are divided randomly or by release year.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from biogeomnet.data.index import ComplexRecord


@dataclass
class SplitResult:
    train: list[str]
    val: list[str]
    test: list[str]

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def split_pool(
    pool: list[ComplexRecord],
    strategy: str,
    val_fraction: float,
    temporal_cutoff_year: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Split the train/val pool into (train_codes, val_codes)."""
    if strategy == "temporal":
        train, val = [], []
        for rec in pool:
            if rec.release_year is not None and rec.release_year < temporal_cutoff_year:
                train.append(rec.pdb_code)
            else:
                val.append(rec.pdb_code)
        return train, val

    if strategy == "random":
        codes = [rec.pdb_code for rec in pool]
        rng = random.Random(seed)
        rng.shuffle(codes)
        n_val = int(round(len(codes) * val_fraction))
        return codes[n_val:], codes[:n_val]

    raise ValueError(f"Unknown split strategy: {strategy!r}")


def build_splits(
    pool_records: list[ComplexRecord],
    core_codes: set[str],
    available_codes: set[str],
    strategy: str,
    val_fraction: float,
    temporal_cutoff_year: int,
    pk_min: float,
    pk_max: float,
    seed: int,
) -> SplitResult:
    """Assemble train/val/test from index records, core list, and on-disk codes."""
    usable = [
        rec
        for rec in pool_records
        if rec.pdb_code in available_codes and pk_min <= rec.pk <= pk_max
    ]

    test = sorted(c for c in core_codes if c in available_codes)
    test_set = set(test)

    pool = [rec for rec in usable if rec.pdb_code not in test_set]
    train, val = split_pool(pool, strategy, val_fraction, temporal_cutoff_year, seed)

    overlaps = {
        "train/test": set(train) & test_set,
        "validation/test": set(val) & test_set,
        "train/validation": set(train) & set(val),
    }
    for split_pair, shared_codes in overlaps.items():
        if shared_codes:
            raise ValueError(f"Split overlap ({split_pair}): {sorted(shared_codes)[:5]}")

    return SplitResult(train=sorted(train), val=sorted(val), test=test)


def write_splits(
    result: SplitResult,
    labels: dict[str, float],
    out_dir: str | Path,
) -> None:
    """Write split code lists and a pK label table to disk as JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, codes in asdict(result).items():
        (out_dir / f"{name}.txt").write_text("\n".join(codes) + "\n", encoding="utf-8")

    label_table = {c: labels[c] for c in (result.train + result.val + result.test) if c in labels}
    (out_dir / "labels.json").write_text(json.dumps(label_table, indent=2), encoding="utf-8")
