"""Compare dot-bracket and MSA training summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _loss_curve(summary: Dict[str, Any]) -> List[float]:
    metrics = summary.get("epoch_metrics") or []
    return [float(entry.get("loss_estimate", 0.0)) for entry in metrics]


def _visible_dim(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("visible_dim", 0))


def _fallback_count(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("fallback_sequences", 0))


def compare_struct_modes(dot_summary: Dict[str, Any], msa_summary: Dict[str, Any]) -> Dict[str, Any]:
    dot_loss = _loss_curve(dot_summary)
    msa_loss = _loss_curve(msa_summary)
    epochs = min(len(dot_loss), len(msa_loss))
    dot_visible = _visible_dim(dot_summary)
    msa_visible = _visible_dim(msa_summary)
    result: Dict[str, Any] = {
        "epochs_compared": epochs,
        "dot": {
            "loss": dot_loss,
            "visible_dim": dot_visible,
            "fallback_sequences": _fallback_count(dot_summary),
        },
        "msa": {
            "loss": msa_loss,
            "visible_dim": msa_visible,
        },
    }
    if epochs:
        result["final_loss_delta"] = dot_loss[epochs - 1] - msa_loss[epochs - 1]
    else:
        result["final_loss_delta"] = 0.0
    result["visible_dim_delta"] = dot_visible - msa_visible
    return result


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dot_summary", type=Path, help="Path to dot-bracket summary.json")
    parser.add_argument("msa_summary", type=Path, help="Path to MSA summary.json")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON path for comparison report.",
    )
    return parser.parse_args(argv)


def _main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    dot_data = load_summary(args.dot_summary)
    msa_data = load_summary(args.msa_summary)
    report = compare_struct_modes(dot_data, msa_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
