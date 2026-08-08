#!/usr/bin/env python3
"""Export solver-independent QUBO coefficient bundles for the paper targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selex_rbm.qubo.builder import build_qubo_problem, load_rbm_parameters
from selex_rbm.qubo.config import load_qubo_config
from selex_rbm.qubo.export import write_qubo_input_bundle

MANIFEST_DESCRIPTION = (
    "Solver-independent QUBO coefficient bundles for the recorded publication protocols"
)

PAPER_TARGETS = {
    "RAPT3": {
        "dataset": "RAPT3",
        "target": "Integrin alphaVbeta3",
        "solver": "SQBM+",
        "config": "config/reference/qubo_rapt3.toml",
        "output_subdir": "RAPT3",
    },
    "RAPT4": {
        "dataset": "RAPT4",
        "target": "hFGF9",
        "solver": "SQBM+",
        "config": "config/reference/qubo_rapt4.toml",
        "output_subdir": "RAPT4",
    },
    "RAPT1": {
        "dataset": "RAPT1",
        "target": "human transglutaminase 2 (TG2)",
        "solver": "SQBM+",
        "config": "config/reference/qubo_rapt1.toml",
        "output_subdir": "RAPT1",
    },
    "RAPT1_FIXSTARS": {
        "dataset": "RAPT1",
        "target": "human transglutaminase 2 (TG2)",
        "solver": "Fixstars Amplify AE",
        "config": "config/reference/qubo_rapt1_fixstars.toml",
        "output_subdir": "RAPT1_fixstars",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_target(protocol: str, output_root: Path) -> dict[str, object]:
    specification = PAPER_TARGETS[protocol]
    dataset = str(specification["dataset"])
    config_relative = str(specification["config"])
    config_path = REPO_ROOT / config_relative
    config = load_qubo_config(config_path)
    checkpoint_path = config.checkpoint_dir / f"checkpoint_epoch_{config.epoch}.pth"
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO_ROOT / checkpoint_path

    params = load_rbm_parameters(checkpoint_path)
    problem = build_qubo_problem(
        params,
        weight_constraint=config.weight_constraint,
        max_hiddens=config.max_hiddens,
    )
    relative_checkpoint = checkpoint_path.relative_to(REPO_ROOT)
    files = write_qubo_input_bundle(
        problem,
        output_dir=output_root / str(specification["output_subdir"]),
        dataset=dataset,
        target=str(specification["target"]),
        checkpoint_path=checkpoint_path,
        source_config=config_relative,
    )

    # Replace the filesystem path written for hashing with its portable release path.
    metadata = json.loads(files["metadata"].read_text(encoding="utf-8"))
    metadata["checkpoint"] = relative_checkpoint.as_posix()
    metadata["protocol"] = protocol
    metadata["solver"] = str(specification["solver"])
    metadata["source_config_sha256"] = _sha256(config_path)
    files["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "protocol": protocol,
        "dataset": dataset,
        "target": specification["target"],
        "solver": specification["solver"],
        "source_config": config_relative,
        "source_config_sha256": _sha256(config_path),
        "checkpoint": relative_checkpoint.as_posix(),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "files": {
            key: {
                "path": path.relative_to(output_root).as_posix(),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for key, path in sorted(files.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "paper_results" / "qubo_inputs",
        help="Destination directory (default: paper_results/qubo_inputs).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(PAPER_TARGETS),
        default=sorted(PAPER_TARGETS),
        help="Paper QUBO protocol identifiers to export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    entries = [export_target(dataset, output_root) for dataset in args.datasets]
    manifest_path = output_root / "manifest.json"
    manifest = {
        "schema_version": 1,
        "description": MANIFEST_DESCRIPTION,
        "energy_convention": "x^T Q x + offset; upper-triangle terms once",
        "entries": entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
