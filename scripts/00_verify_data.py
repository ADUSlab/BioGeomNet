#!/usr/bin/env python
"""Verify downloaded PDBbind structures against the index files.

Run:
    python scripts/00_verify_data.py
    python scripts/00_verify_data.py paths.raw_root=/data/pdbbind_v2020

Reports how many indexed complexes have their structure files present on disk,
how many are missing, and how many CASF-2016 test complexes were located.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf  # noqa: E402

from biogeomnet.data.index import parse_index_data, read_core_set_list  # noqa: E402
from biogeomnet.data.verify import verify  # noqa: E402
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
    log = get_logger("verify", cfg.logging.level)

    raw_root = Path(cfg.paths.raw_root)
    index_path = index_file_for(raw_root, cfg.data.source_set)

    log.info("Parsing index: %s", index_path)
    records = parse_index_data(index_path)
    log.info("Indexed %d complexes in the %s set", len(records), cfg.data.source_set)

    core = read_core_set_list(cfg.paths.casf_core_list)
    log.info("CASF-2016 core list: %d codes", len(core))

    codes = [r.pdb_code for r in records]
    result = verify(raw_root, codes)
    log.info("Structure files present: %d", len(result.found))
    log.info("Missing directories: %d", len(result.missing_folder))
    log.info("Missing required files: %d", len(result.missing_required))

    core_present = sum(1 for c in core if c in result.found)
    log.info("CASF-2016 complexes found on disk: %d / %d", core_present, len(core))

    if result.missing_folder[:5]:
        log.warning("Examples missing folder: %s", result.missing_folder[:5])


if __name__ == "__main__":
    main()
