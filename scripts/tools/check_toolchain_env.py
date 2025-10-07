#!/usr/bin/env python3
"""Check availability of external toolchain binaries used in the structural pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass
class ToolStatus:
    name: str
    command: str
    present: bool
    path: str | None


TOOLCHAINS: Dict[str, List[tuple[str, str]]] = {
    "toolchain_a": [
        ("MMseqs2 easy-linclust", "mmseqs"),
        ("Complet+", "complet"),
        ("FASTAptamerR", "FASTAptamer_enrich.R"),
        ("MAFFT", "mafft"),
    ],
    "toolchain_b": [
        ("AptamerRunner", "aptamer-runner"),
        ("GraphClust2", "graphclust2"),
        ("RNAscClust", "rnascclust"),
    ],
    "toolchain_c": [
        ("LocARNA", "mlocarna"),
        ("MAFFT --xinsi", "mafft"),
        ("LinearSankoff", "linearSankoff"),
        ("LinearTurboFold", "linearturbofold"),
    ],
}


def check_command(command: str) -> ToolStatus:
    path = shutil.which(command)
    return ToolStatus(
        name=command,
        command=command,
        present=path is not None,
        path=path,
    )


def check_toolchain(toolchain: str) -> List[ToolStatus]:
    definitions = TOOLCHAINS.get(toolchain)
    if definitions is None:
        raise ValueError(f"Unknown toolchain '{toolchain}'")
    return [check_command(cmd) for _, cmd in definitions]


def run(toolchains: Iterable[str]) -> Dict[str, List[ToolStatus]]:
    results: Dict[str, List[ToolStatus]] = {}
    for name in toolchains:
        results[name] = check_toolchain(name)
    return results


def format_report(results: Dict[str, List[ToolStatus]]) -> str:
    lines: List[str] = []
    for chain, statuses in results.items():
        lines.append(f"[{chain}]")
        for status in statuses:
            symbol = "✔" if status.present else "✘"
            path = status.path or "(not found)"
            lines.append(f"  {symbol} {status.command}: {path}")
    return "\n".join(lines)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--toolchains",
        type=str,
        default=",".join(TOOLCHAINS.keys()),
        help="Comma-separated list of toolchain keys to check (default: all)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Optional path to write JSON results.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    requested = [item.strip() for item in args.toolchains.split(",") if item.strip()]
    results = run(requested)
    print(format_report(results))
    if args.json:
        payload = {
            chain: [asdict(status) for status in statuses]
            for chain, statuses in results.items()
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
