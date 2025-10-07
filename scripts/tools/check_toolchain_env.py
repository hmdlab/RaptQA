#!/usr/bin/env python3
"""Check availability of external toolchain binaries used in the structural pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

STATUS_OK = "OK"
STATUS_OPTIONAL_MISSING = "OPTIONAL_MISSING"
STATUS_MISSING = "MISSING"
SKIP_VERSION = False


@dataclass(frozen=True)
class ToolDefinition:
    """Definition for an external tool or command that must be present."""

    name: str
    commands: Sequence[str]
    optional: bool = False
    notes: str = ""
    version_args: Sequence[str] | None = ("--version",)


@dataclass(frozen=True)
class ToolchainDefinition:
    """Grouping of tools that serve a structural pipeline stage."""

    description: str
    tools: Sequence[ToolDefinition]


@dataclass
class ToolStatus:
    definition: ToolDefinition
    resolved_command: str | None
    present: bool
    path: str | None
    version: str | None
    notes: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.definition.name,
            "commands": list(self.definition.commands),
            "resolved_command": self.resolved_command,
            "present": self.present,
            "optional": self.definition.optional,
            "path": self.path,
            "version": self.version,
            "notes": self.notes,
        }

    @property
    def severity(self) -> str:
        if self.present:
            return STATUS_OK
        return STATUS_OPTIONAL_MISSING if self.definition.optional else STATUS_MISSING


TOOLCHAINS: Dict[str, ToolchainDefinition] = {
    "sequence_clustering": ToolchainDefinition(
        description="Sequence-based clustering backends",
        tools=(
            ToolDefinition("MMseqs2 easy-linclust", ("mmseqs",)),
            ToolDefinition("Complet+", ("complet", "complet+")),
            ToolDefinition("FASTAptamerR", ("FASTAptamer_enrich.R",)),
            ToolDefinition("MAFFT", ("mafft",)),
        ),
    ),
    "structure_clustering": ToolchainDefinition(
        description="Structure clustering backends",
        tools=(
            ToolDefinition("AptamerRunner CLI", ("aptamer-runner",)),
            ToolDefinition(
                "GraphClust2 CLI",
                ("graphclust2", "graphclust2-run"),
                notes="Install docker-galaxy-graphclust wrapper or expose graphclust2 binary",
            ),
            ToolDefinition(
                "Container runtime (GraphClust2)",
                ("docker", "podman", "singularity"),
                optional=True,
                notes="Required when using the GraphClust2 Docker workflow",
            ),
            ToolDefinition(
                "RNAscClust",
                ("rnascclust",),
                notes="Ensure rnascclust helper scripts are in PATH (see repo external/rnascclust)",
            ),
        ),
    ),
    "msa_generation": ToolchainDefinition(
        description="Structure-aware MSA backends",
        tools=(
            ToolDefinition("LocARNA / MLocARNA", ("mlocarna", "locarna")),
            ToolDefinition(
                "MAFFT --xinsi",
                ("mafft",),
                notes="MAFFT must be >=7.526 with --xinsi enabled",
            ),
            ToolDefinition("LinearSankoff", ("linearSankoff", "LinearSankoff"), optional=True),
            ToolDefinition("LinearTurboFold", ("linearturbofold", "LinearTurboFold"), optional=True),
        ),
    ),
    "struct_feature_generation": ToolchainDefinition(
        description="Structural feature preprocessing",
        tools=(
            ToolDefinition("ViennaRNA RNAfold", ("RNAfold",)),
            ToolDefinition("CapR", ("capr", "CapR"), optional=True),
        ),
    ),
}


def _resolve_command(definition: ToolDefinition) -> tuple[str | None, str | None]:
    for command in definition.commands:
        path = shutil.which(command)
        if path:
            return command, path
    return None, None


def _resolve_version(command: str, definition: ToolDefinition) -> str | None:
    if SKIP_VERSION or not definition.version_args:
        return None
    try:
        result = subprocess.run(
            [command, *definition.version_args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    output = result.stdout.strip() or result.stderr.strip()
    if not output:
        return None
    return output.splitlines()[0]


def check_tool(definition: ToolDefinition) -> ToolStatus:
    command, path = _resolve_command(definition)
    present = command is not None
    version = _resolve_version(command, definition) if present else None
    notes = definition.notes or ""
    return ToolStatus(
        definition=definition,
        resolved_command=command,
        present=present,
        path=path,
        version=version,
        notes=notes,
    )


def check_toolchain(name: str) -> Sequence[ToolStatus]:
    toolchain = TOOLCHAINS.get(name)
    if toolchain is None:
        raise ValueError(f"Unknown toolchain '{name}'")
    return tuple(check_tool(tool) for tool in toolchain.tools)


def run(toolchains: Iterable[str]) -> Dict[str, Sequence[ToolStatus]]:
    results: Dict[str, Sequence[ToolStatus]] = {}
    for name in toolchains:
        results[name] = check_toolchain(name)
    return results


def _symbol_for(status: ToolStatus) -> str:
    if status.present:
        return "✔"
    return "○" if status.definition.optional else "✘"


def format_report(results: Mapping[str, Sequence[ToolStatus]]) -> str:
    lines = []
    for name, statuses in results.items():
        description = TOOLCHAINS[name].description
        lines.append(f"[{name}] {description}")
        for status in statuses:
            symbol = _symbol_for(status)
            cmd = f" ({status.resolved_command})" if status.resolved_command else ""
            version = f" [{status.version}]" if status.version else ""
            path = status.path or "(not found)"
            note = f" -- {status.notes}" if status.notes and not status.present else ""
            lines.append(
                f"  {symbol} {status.definition.name}{cmd}{version}: {path}{note}"
            )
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
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Return success even if required tools are missing.",
    )
    parser.add_argument(
        "--no-version",
        action="store_true",
        help="Skip invoking command --version calls for faster checks.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _write_json(path: Path, results: Mapping[str, Sequence[ToolStatus]]) -> None:
    payload: Dict[str, object] = {}
    for name, statuses in results.items():
        payload[name] = {
            "description": TOOLCHAINS[name].description,
            "tools": [status.as_dict() for status in statuses],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    global SKIP_VERSION
    args = parse_args(argv)
    requested = [item.strip() for item in args.toolchains.split(",") if item.strip()]

    if args.no_version:
        SKIP_VERSION = True

    results = run(requested)
    print(format_report(results))

    if args.json:
        _write_json(args.json, results)

    missing_required = any(
        status.severity == STATUS_MISSING for statuses in results.values() for status in statuses
    )
    if missing_required and not args.allow_missing:
        result_code = 1
    else:
        result_code = 0

    SKIP_VERSION = False
    return result_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
