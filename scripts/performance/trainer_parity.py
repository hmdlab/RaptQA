"""Compare trainer outputs between legacy and service runs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class LegacyMetrics:
    final_epoch: Optional[int]
    final_metrics: Dict[str, Dict[str, float]]
    record_count: int
    run_metadata: Dict[str, Any]


@dataclass
class ServiceMetrics:
    epochs_requested: int
    epochs_completed: int
    final_epoch_metrics: Optional[Dict[str, Any]]
    epoch_history_count: int
    run_metadata: Dict[str, Any]
    vram_decisions: List[Dict[str, Any]]


def _load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_legacy_metrics(run_dir: Path) -> LegacyMetrics:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Legacy metrics not found: {metrics_path}")

    final_epoch_by_split: Dict[str, int] = {}
    final_metrics: Dict[str, Dict[str, float]] = {}
    record_count = 0

    for record in _load_jsonl(metrics_path):
        phase = record.get("phase")
        if phase != "main":
            continue
        record_count += 1
        epoch = int(record.get("epoch", -1))
        split = str(record.get("split", "unknown"))
        if epoch >= final_epoch_by_split.get(split, -1):
            final_epoch_by_split[split] = epoch
            metrics = {
                key: float(value)
                for key, value in record.get("metrics", {}).items()
                if isinstance(value, (int, float))
            }
            final_metrics[split] = metrics

    final_epoch = max(final_epoch_by_split.values()) if final_epoch_by_split else None

    metadata_path = run_dir / "run_metadata.json"
    run_metadata: Dict[str, Any]
    if metadata_path.exists():
        run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        run_metadata = {}

    return LegacyMetrics(
        final_epoch=final_epoch,
        final_metrics=final_metrics,
        record_count=record_count,
        run_metadata=run_metadata,
    )


def load_service_metrics(run_dir: Path) -> ServiceMetrics:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Service summary not found: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    epoch_metrics = list(summary.get("epoch_metrics", []))
    final_epoch_metrics = epoch_metrics[-1] if epoch_metrics else None

    epoch_history_count = sum(1 for _ in _load_jsonl(run_dir / "epoch_history.jsonl"))

    metadata_path = run_dir / "run_metadata.json"
    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    vram_decisions = list(_load_jsonl(run_dir / "vram_decisions.jsonl"))

    return ServiceMetrics(
        epochs_requested=int(summary.get("epochs_requested", 0) or 0),
        epochs_completed=int(summary.get("epochs_completed", 0) or 0),
        final_epoch_metrics=final_epoch_metrics,
        epoch_history_count=epoch_history_count,
        run_metadata=run_metadata,
        vram_decisions=vram_decisions,
    )


def compute_diff(legacy: LegacyMetrics, service: ServiceMetrics) -> Dict[str, Any]:
    diff: Dict[str, Any] = {}

    if legacy.final_epoch is not None:
        diff["epoch_gap"] = legacy.final_epoch - service.epochs_completed
    else:
        diff["epoch_gap"] = None

    legacy_train_metrics = legacy.final_metrics.get("train")
    service_loss = None
    if service.final_epoch_metrics:
        service_loss = service.final_epoch_metrics.get("loss_estimate")

    if legacy_train_metrics is not None and service_loss is not None:
        legacy_loss = legacy_train_metrics.get("loss")
        if legacy_loss is not None:
            diff["train_loss_delta"] = service_loss - legacy_loss
    else:
        diff["train_loss_delta"] = None

    diff["legacy_records"] = legacy.record_count
    diff["service_epoch_history"] = service.epoch_history_count

    if service.vram_decisions:
        diff["service_vram_status"] = service.vram_decisions[-1].get("status")
    else:
        diff["service_vram_status"] = None

    return diff


def build_summary(legacy_dir: Path, service_dir: Path) -> Dict[str, Any]:
    legacy = load_legacy_metrics(legacy_dir)
    service = load_service_metrics(service_dir)
    diff = compute_diff(legacy, service)

    summary = {
        "legacy_run": {
            "path": str(legacy_dir),
            "final_epoch": legacy.final_epoch,
            "final_metrics": legacy.final_metrics,
            "record_count": legacy.record_count,
            "metadata": legacy.run_metadata,
        },
        "service_run": {
            "path": str(service_dir),
            "epochs_requested": service.epochs_requested,
            "epochs_completed": service.epochs_completed,
            "final_epoch_metrics": service.final_epoch_metrics,
            "epoch_history_count": service.epoch_history_count,
            "metadata": service.run_metadata,
            "vram_decisions": service.vram_decisions[-1] if service.vram_decisions else None,
        },
        "diff": diff,
    }
    return summary


def build_dashboard_record(case: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    """Create a flattened record suitable for dashboards."""

    legacy_run = summary.get("legacy_run", {})
    service_run = summary.get("service_run", {})
    diff = summary.get("diff", {})

    legacy_train = (legacy_run.get("final_metrics") or {}).get("train") or {}
    legacy_loss = legacy_train.get("loss")
    service_metrics = service_run.get("final_epoch_metrics") or {}
    service_loss = service_metrics.get("loss_estimate")

    record = {
        "case": case,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "legacy_final_epoch": legacy_run.get("final_epoch"),
        "service_epochs_completed": service_run.get("epochs_completed"),
        "epoch_gap": diff.get("epoch_gap"),
        "legacy_train_loss": legacy_loss,
        "service_loss_estimate": service_loss,
        "train_loss_delta": diff.get("train_loss_delta"),
        "legacy_record_count": diff.get("legacy_records"),
        "service_epoch_history": diff.get("service_epoch_history"),
        "service_vram_status": diff.get("service_vram_status"),
    }
    return record


def _load_dashboard_cases(dashboard_json: Path) -> Dict[str, Dict[str, Any]]:
    if not dashboard_json.exists():
        return {}
    try:
        payload = json.loads(dashboard_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    cases = payload.get("cases")
    if isinstance(cases, dict):
        return {str(key): value for key, value in cases.items() if isinstance(value, dict)}
    return {}


def update_dashboard_store(
    record: Dict[str, Any],
    *,
    dashboard_json: Optional[Path] = None,
    dashboard_markdown: Optional[Path] = None,
) -> None:
    """Update aggregated dashboard outputs with the provided record."""

    cases: Dict[str, Dict[str, Any]] = {}
    if dashboard_json is not None:
        cases.update(_load_dashboard_cases(dashboard_json))

    cases[record["case"]] = {k: v for k, v in record.items() if k != "case"}
    sorted_cases = dict(sorted(cases.items(), key=lambda item: item[0]))
    generated_at = datetime.now(timezone.utc).isoformat()

    if dashboard_json is not None:
        dashboard_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": generated_at,
            "cases": sorted_cases,
        }
        dashboard_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if dashboard_markdown is not None:
        dashboard_markdown.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "| Case | Legacy Final Epoch | Service Epochs | Train Loss (legacy) | Loss Estimate (service) | ΔLoss |",
            "|------|--------------------|----------------|----------------------|-------------------------|-------|",
        ]
        for case_name, case_data in sorted_cases.items():
            legacy_epoch = case_data.get("legacy_final_epoch")
            service_epoch = case_data.get("service_epochs_completed")
            legacy_loss = case_data.get("legacy_train_loss")
            service_loss = case_data.get("service_loss_estimate")
            delta = case_data.get("train_loss_delta")
            lines.append(
                "| {case} | {legacy_epoch} | {service_epoch} | {legacy_loss} | {service_loss} | {delta} |".format(
                    case=case_name,
                    legacy_epoch=_format_value(legacy_epoch),
                    service_epoch=_format_value(service_epoch),
                    legacy_loss=_format_float(legacy_loss),
                    service_loss=_format_float(service_loss),
                    delta=_format_float(delta),
                )
            )
        dashboard_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_float(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)


def write_output(summary: Dict[str, Any], output_json: Optional[Path], output_markdown: Optional[Path]) -> None:
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if output_markdown:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        lines = ["| Key | Legacy | Service |", "|------|--------|---------|"]
        legacy_meta = summary["legacy_run"]
        service_meta = summary["service_run"]
        diff = summary["diff"]

        lines.append(
            f"| Final Epoch | {legacy_meta.get('final_epoch')} | {service_meta.get('epochs_completed')} |"
        )
        legacy_train = legacy_meta.get("final_metrics", {}).get("train") or {}
        service_loss = (service_meta.get("final_epoch_metrics") or {}).get("loss_estimate")
        lines.append(
            f"| Train Loss | {legacy_train.get('loss')} | {service_loss} |"
        )
        lines.append(
            f"| Epoch Gap | {diff.get('epoch_gap')} | — |"
        )
        lines.append(
            f"| VRAM Status | n/a | {service_meta.get('vram_decisions', {}).get('status') if service_meta.get('vram_decisions') else service_meta.get('vram_decisions')} |"
        )
        output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare legacy vs service trainer runs")
    parser.add_argument("--legacy", type=Path, required=True, help="Legacy run directory containing metrics.jsonl")
    parser.add_argument("--service", type=Path, required=True, help="Service telemetry directory (summary.json + epoch history)")
    parser.add_argument("--output-json", type=Path, help="Optional path to write JSON summary")
    parser.add_argument("--output-markdown", type=Path, help="Optional path to write Markdown summary table")
    parser.add_argument("--dashboard-json", type=Path, help="Aggregated dashboard JSON path (updated per case)")
    parser.add_argument("--dashboard-markdown", type=Path, help="Aggregated dashboard Markdown path (updated per case)")
    parser.add_argument("--case", help="Identifier for the comparison case (required with dashboard outputs)")

    args = parser.parse_args(argv)

    summary = build_summary(args.legacy, args.service)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    write_output(summary, args.output_json, args.output_markdown)

    if args.dashboard_json or args.dashboard_markdown:
        if not args.case:
            parser.error("--case is required when using dashboard outputs")
        record = build_dashboard_record(args.case, summary)
        update_dashboard_store(
            record,
            dashboard_json=args.dashboard_json,
            dashboard_markdown=args.dashboard_markdown,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
