#!/usr/bin/env python
"""Featurise complexes as multi-layer graph records.

Process one complex:
    python scripts/02_featurize.py code=1a30

Process all complexes in the split files:
    python scripts/02_featurize.py

Records are written as compressed .npz under paths.processed_root.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf  # noqa: E402

from biogeomnet.data.complex_graph import featurize_complex, save_record  # noqa: E402
from biogeomnet.data.verify import index_complex_folders  # noqa: E402
from biogeomnet.utils.logging import get_logger  # noqa: E402
from biogeomnet.utils.seed import set_seed  # noqa: E402


def _worker(args) -> tuple[str, bool, str]:
    """Featurise and save one complex."""
    code, folder, label, processed_root = args
    try:
        rec = featurize_complex(code, folder, label)
        save_record(rec, Path(processed_root) / f"{code}.npz")
        return code, True, ""
    except Exception as exc:  # noqa: BLE001
        return code, False, str(exc)


def load_labels(splits_root: Path) -> dict[str, float]:
    with open(splits_root / "labels.json", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    base = OmegaConf.load("configs/default.yaml")
    cli = OmegaConf.from_cli()
    cfg = OmegaConf.merge(base, cli)
    set_seed(cfg.seed)
    log = get_logger("featurize", cfg.logging.level)

    raw_root = Path(cfg.paths.raw_root)
    processed_root = Path(cfg.paths.processed_root)
    processed_root.mkdir(parents=True, exist_ok=True)
    folders = index_complex_folders(raw_root)
    labels = load_labels(Path(cfg.paths.splits_root))

    single = cli.get("code", None)
    if single is not None:
        code = str(single).lower()
        if code not in folders:
            log.error("Code %s not found on disk under %s", code, raw_root)
            return
        if code not in labels:
            label_path = Path(cfg.paths.splits_root) / "labels.json"
            log.error("Code %s is absent from %s", code, label_path)
            return
        label = labels[code]
        t0 = time.perf_counter()
        rec = featurize_complex(code, folders[code], label)
        dt = time.perf_counter() - t0
        log.info(
            "code=%s atoms=%d ligand=%d cov=%d inter=%d prox=%d  (%.2fs)",
            code,
            rec["pos"].shape[0],
            int(rec["is_ligand"].sum()),
            rec["edge_index_covalent"].shape[1],
            rec["edge_index_interaction"].shape[1],
            rec["edge_index_proximity"].shape[1],
            dt,
        )
        if "geom_node" in rec:
            log.info(
                "geometry: surface_ok=%d spectrum_ok=%d geom_node=%s geom_global=%s",
                int(rec["surface_ok"]),
                int(rec["spectrum_ok"]),
                rec["geom_node"].shape,
                rec["geom_global"].shape,
            )
        out = processed_root / f"{code}.npz"
        save_record(rec, out)
        log.info("Wrote %s", out)
        return

    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    codes = sorted(c for c in labels if c in folders)
    skip_existing = bool(cli.get("skip_existing", True))
    if skip_existing:
        codes = [c for c in codes if not (processed_root / f"{c}.npz").is_file()]

    n_workers = int(cli.get("workers", 0)) or max(1, min((os.cpu_count() or 2) - 1, 8))
    log.info("Batch featurising %d complexes on %d workers", len(codes), n_workers)

    tasks = [(c, str(folders[c]), labels[c], str(cfg.paths.processed_root)) for c in codes]
    failures = []
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futures):
            code, ok, err = fut.result()
            done += 1
            if not ok:
                failures.append((code, err))
            if done % 500 == 0:
                rate = done / (time.perf_counter() - t0)
                eta = (len(tasks) - done) / rate / 60 if rate > 0 else 0
                log.info("%d/%d (%.1f complexes/s, ETA %.1f min)", done, len(tasks), rate, eta)
    log.info("Completed: %d successful, %d failed", len(tasks) - len(failures), len(failures))
    if failures:
        failure_path = processed_root / "_failures.json"
        failure_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        log.warning("Failure records written to %s", failure_path)


if __name__ == "__main__":
    main()
