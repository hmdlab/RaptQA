"""Bridges legacy HT-SELEX FASTQ extraction into the modular preprocess API."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import importlib
import warnings


@dataclass
class HtSelexExtractorConfig:
    """Configuration for extracting HT-SELEX artefacts from FASTQ files."""

    data_dir: Path
    forward_primer: str
    reverse_primer: str
    min_length: int
    max_length: int
    top_n: int = 50
    dpi: int = 300
    save_pdf: bool = True


def load_extractor_config(path: str | Path) -> HtSelexExtractorConfig:
    """Load :class:`HtSelexExtractorConfig` from a TOML file."""

    import tomllib

    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    return HtSelexExtractorConfig(
        data_dir=Path(payload["data_dir"]),
        forward_primer=str(payload["forward_primer"]),
        reverse_primer=str(payload["reverse_primer"]),
        min_length=int(payload.get("min_length", payload["max_length"])),
        max_length=int(payload["max_length"]),
        top_n=int(payload.get("top_n", 50)),
        dpi=int(payload.get("dpi", 300)),
        save_pdf=bool(payload.get("save_pdf", True)),
    )


@contextmanager
def _patched_legacy_config(config: HtSelexExtractorConfig):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        legacy = importlib.import_module("selex_rbm.legacy.fastq_htselex_dataset_extractor")

    attributes = {
        "FORWARD_PRIMER": config.forward_primer,
        "REVERSE_PRIMER": config.reverse_primer,
        "DATA_DIR": config.data_dir,
        "MIN_LEN": config.min_length,
        "MAX_LEN": config.max_length,
        "TOP_N": config.top_n,
        "DPI": config.dpi,
        "SAVE_PDF": config.save_pdf,
    }

    backup = {name: getattr(legacy, name) for name in attributes}
    try:
        for name, value in attributes.items():
            setattr(legacy, name, value)
        yield legacy
    finally:
        for name, value in backup.items():
            setattr(legacy, name, value)


def _collect_tree_snapshot(root: Path) -> Dict[Path, float]:
    snapshot: Dict[Path, float] = {}
    for path in root.rglob("*"):
        snapshot[path] = path.stat().st_mtime
    return snapshot


def _diff_snapshots(before: Dict[Path, float], after: Dict[Path, float]) -> List[Path]:
    new_paths = [path for path in after if path not in before]
    modified = [path for path in after if path in before and after[path] != before[path]]
    return sorted(set(new_paths + modified))


def extract_htselex_dataset(config: HtSelexExtractorConfig) -> List[Path]:
    """Run the legacy extractor with the supplied configuration.

    Returns the list of files that were newly created or modified.
    """

    data_dir = config.data_dir
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    before_snapshot = _collect_tree_snapshot(data_dir)

    with _patched_legacy_config(config) as legacy:
        try:
            legacy.main()
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise RuntimeError(
                    f"Legacy extractor exited with status {exc.code}. Check inputs."
                ) from exc

    after_snapshot = _collect_tree_snapshot(data_dir)
    changed_paths = [
        path for path in _diff_snapshots(before_snapshot, after_snapshot) if path.is_file()
    ]
    if not changed_paths:
        changed_paths = [path for path in data_dir.iterdir() if path.is_file()]
    return sorted(changed_paths)


__all__ = [
    "HtSelexExtractorConfig",
    "load_extractor_config",
    "extract_htselex_dataset",
]
