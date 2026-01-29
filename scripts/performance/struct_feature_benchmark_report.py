#!/usr/bin/env python3
"""Benchmark structural-feature training configurations and emit JSON summaries."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterable, List

from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services


def _slugify_tag(tag: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", tag.strip().lower()).strip("_")
    return slug or "struct_feature"


def _parse_features(raw: str) -> List[str]:
    return [chunk.strip().replace("-", "_") for chunk in raw.split(",") if chunk.strip()]


def _run_once(
    *,
    config_path: Path,
    output_dir: Path,
    enabled_features: Iterable[str],
    cache_root: Path | None,
    parallel_backend: str | None,
    parallel_workers: int | None,
) -> dict:
    cfg = load_training_config(str(config_path))
    cfg.runtime.struct_features.enabled = list(enabled_features)
    if cache_root is not None:
        cfg.runtime.struct_features.cache_root = str(cache_root)
    if parallel_backend is not None or parallel_workers is not None:
        cfg.runtime.struct_features.parallel.apply_overrides(
            backend=parallel_backend, max_workers=parallel_workers
        )

    start = time.monotonic()
    summary = run_trainer_with_services(cfg, output_dir=output_dir)
    elapsed = time.monotonic() - start
    return {
        "elapsed_seconds": elapsed,
        "struct_features": summary.get("struct_features", {}),
        "output_dir": str(output_dir),
    }


def _write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _append_note(path: Path, tag: str, on_summary: dict, off_summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    delta = on_summary.get("elapsed_seconds", 0) - off_summary.get("elapsed_seconds", 0)
    lines = [
        f"## {tag}",
        f"- struct on: {on_summary.get('elapsed_seconds', 0):.3f} s",
        f"- struct off: {off_summary.get('elapsed_seconds', 0):.3f} s",
        f"- delta (on-off): {delta:.3f} s",
        "",
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Base training config (TOML)")
    parser.add_argument("--note", type=Path, default=Path("artifacts/struct_cache/benchmark.md"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/struct_cache/benchmarks")
    )
    parser.add_argument("--tag", default="struct-feature-benchmark")
    parser.add_argument("--struct-features", default="sequence,per_base,msa")
    parser.add_argument("--struct-cache-root", type=Path, default=None)
    parser.add_argument("--struct-parallel-backend", default=None)
    parser.add_argument("--struct-parallel-workers", type=int, default=None)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    slug = _slugify_tag(args.tag)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    on_dir = output_dir / f"{slug}_struct_on"
    off_dir = output_dir / f"{slug}_struct_off"

    on_summary = _run_once(
        config_path=args.config,
        output_dir=on_dir,
        enabled_features=_parse_features(args.struct_features),
        cache_root=args.struct_cache_root,
        parallel_backend=args.struct_parallel_backend,
        parallel_workers=args.struct_parallel_workers,
    )
    off_summary = _run_once(
        config_path=args.config,
        output_dir=off_dir,
        enabled_features=[],
        cache_root=args.struct_cache_root,
        parallel_backend=args.struct_parallel_backend,
        parallel_workers=args.struct_parallel_workers,
    )

    _write_summary(output_dir / f"{slug}_struct_on.json", on_summary)
    _write_summary(output_dir / f"{slug}_struct_off.json", off_summary)
    _append_note(args.note, args.tag, on_summary, off_summary)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
