"""Run structural-feature smoke benches and exit with non-zero on failure.

This script invokes `struct_feature_benchmark_report.py` using the toy smoke
configuration, records the ON/OFF timings, and prints the delta. It is designed
for automation (CI/cron) so external tooling can parse the JSON artefacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from subprocess import CalledProcessError, run

from scripts.performance.struct_feature_benchmark_report import _slugify_tag


def run_smoke(
    config: Path,
    *,
    note: Path,
    output_dir: Path,
    cache_root: Path | None,
    struct_features: str,
    parallel_backend: str | None,
    parallel_workers: int | None,
    tag: str,
) -> None:
    cmd = [
        "python",
        "scripts/performance/struct_feature_benchmark_report.py",
        "--config",
        str(config),
        "--note",
        str(note),
        "--output-dir",
        str(output_dir),
        "--tag",
        tag,
        "--struct-features",
        struct_features,
    ]
    if cache_root is not None:
        cmd.extend(["--struct-cache-root", str(cache_root)])
    if parallel_backend is not None:
        cmd.extend(["--struct-parallel-backend", parallel_backend])
    if parallel_workers is not None:
        cmd.extend(["--struct-parallel-workers", str(parallel_workers)])

    result = run(cmd, check=True, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    slug = _slugify_tag(tag)
    on_path = output_dir / f"{slug}_struct_on.json"
    off_path = output_dir / f"{slug}_struct_off.json"

    on_summary = json.loads(on_path.read_text(encoding="utf-8"))
    off_summary = json.loads(off_path.read_text(encoding="utf-8"))
    delta = on_summary.get("elapsed_seconds", 0) - off_summary.get("elapsed_seconds", 0)
    print(f"Structural feature smoke delta (ON-OFF): {delta:.3f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/tests/toy_smoke.toml", type=Path)
    parser.add_argument("--note", default="artifacts/struct_cache/benchmark.md", type=Path)
    parser.add_argument("--output-dir", default="artifacts/struct_cache/benchmarks", type=Path)
    parser.add_argument("--cache-root", default="artifacts/struct_cache/test_cache", type=Path)
    parser.add_argument("--struct-features", default="sequence,per_base,msa")
    parser.add_argument("--struct-parallel-backend", default="thread")
    parser.add_argument("--struct-parallel-workers", default=2, type=int)
    parser.add_argument("--tag", default="struct-feature-smoke")

    args = parser.parse_args()
    try:
        run_smoke(
            args.config,
            note=args.note,
            output_dir=args.output_dir,
            cache_root=args.cache_root,
            struct_features=args.struct_features,
            parallel_backend=args.struct_parallel_backend,
            parallel_workers=args.struct_parallel_workers,
            tag=args.tag,
        )
    except CalledProcessError as exc:  # pragma: no cover
        print(exc.stdout)
        print(exc.stderr)
        return exc.returncode
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
