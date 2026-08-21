#!/usr/bin/env python
"""Build train, validation and CASF-2016 test splits.

Run:
    python scripts/01_build_splits.py
    python scripts/01_build_splits.py data.split_strategy=temporal

Writes train.txt, val.txt, test.txt and labels.json to paths.splits_root.
The test set is the CASF-2016 core set, removed from the train/val pool to
prevent leakage.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf  # noqa: E402

from biogeomnet.data.index import parse_index_data, read_core_set_list  # noqa: E402
from biogeomnet.data.split import build_splits, write_splits  # noqa: E402
from biogeomnet.data.verify import index_complex_folders  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402
from biogeomnet.utils.seed import set_seed  # noqa: E402


def index_file_for(raw_root: Path, source_set: str) -> Path:
    name = {
        "general": "INDEX_general_PL_data.2020",
        "refined": "INDEX_refined_data.2020",
    }[source_set]
    return raw_root / "index" / name


def main() -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.from_cli(),
    )
    set_seed(cfg.seed)
    log = get_logger("split", cfg.logging.level)

    raw_root = Path(cfg.paths.raw_root)
    records = parse_index_data(index_file_for(raw_root, cfg.data.source_set))
    core = read_core_set_list(cfg.paths.casf_core_list)
    available = set(index_complex_folders(raw_root).keys())
    log.info(
        "records=%d  core=%d  on_disk=%d", len(records), len(core), len(available)
    )

    result = build_splits(
        pool_records=records,
        core_codes=core,
        available_codes=available,
        strategy=cfg.data.split_strategy,
        val_fraction=cfg.data.val_fraction,
        temporal_cutoff_year=cfg.data.temporal_cutoff_year,
        pk_min=cfg.data.pk_min,
        pk_max=cfg.data.pk_max,
        seed=cfg.seed,
    )
    log.info("Split sizes (%s): %s", cfg.data.split_strategy, result.sizes())

    labels = {r.pdb_code: r.pk for r in records}
    write_splits(result, labels, cfg.paths.splits_root)
    log.info("Wrote splits to %s", cfg.paths.splits_root)


if __name__ == "__main__":
    main()
