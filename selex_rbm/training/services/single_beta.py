"""Helpers and dataclasses for the SingleBeta workflow adapter."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


@dataclass(slots=True)
class SingleBetaConfig:
    """Configuration options for running the SingleBeta workflow."""

    round_id: str
    input_counts_path: Path
    output_suffix: str
    inherit_eval: bool

    def __post_init__(self) -> None:
        if not self.round_id:
            raise ValueError("SingleBetaConfig.round_id must be a non-empty string")
        resolved = Path(self.input_counts_path).expanduser()
        if not resolved.exists():
            raise ValueError("SingleBetaConfig.input_counts_path must exist")
        object.__setattr__(self, "input_counts_path", resolved)
        if not self.output_suffix:
            raise ValueError("SingleBetaConfig.output_suffix must be non-empty")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "input_counts_path": str(self.input_counts_path),
            "output_suffix": self.output_suffix,
            "inherit_eval": self.inherit_eval,
        }


def write_single_beta_summary(
    output_dir: Path,
    *,
    summary_data: Mapping[str, Any],
    json_filename: str = "single_beta_summary.json",
    markdown_filename: str = "single_beta_summary.md",
) -> Tuple[Path, Path]:
    """Persist SingleBeta summary artefacts in JSON and Markdown formats."""

    base_dir = output_dir / "single_beta"
    base_dir.mkdir(parents=True, exist_ok=True)

    timestamp = dt.datetime.now(tz=dt.timezone.utc).isoformat()
    json_payload: Dict[str, Any] = {"generated_at": timestamp}
    json_payload.update(summary_data)

    json_path = base_dir / json_filename
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(json_payload, fp, indent=2, ensure_ascii=False)

    markdown_lines = [
        f"# SingleBeta Summary: {summary_data.get('round_id', 'unknown')}",
        "",
        f"- Generated at: {timestamp}",
    ]

    run_id = summary_data.get("run_id")
    if run_id:
        markdown_lines.append(f"- Run ID: {run_id}")

    metrics = summary_data.get("metrics", {})
    if isinstance(metrics, Mapping):
        markdown_lines.append("")
        markdown_lines.append("## Metrics")
        for key, value in metrics.items():
            markdown_lines.append(f"- {key}: {value}")

    notes = summary_data.get("notes")
    if notes:
        markdown_lines.append("")
        markdown_lines.append("## Notes")
        markdown_lines.append(str(notes))

    markdown_path = base_dir / markdown_filename
    markdown_path.write_text("\n".join(markdown_lines).strip() + "\n", encoding="utf-8")

    return json_path, markdown_path


__all__ = [
    "SingleBetaConfig",
    "write_single_beta_summary",
    "SingleBetaWorkflowAdapter",
]


class SingleBetaWorkflowAdapter:
    """Coordinate the SingleBeta workflow across training, eval, and analysis."""

    def __init__(
        self,
        *,
        config: SingleBetaConfig,
        output_dir: Path,
        summary_writer: Callable[..., Tuple[Path, Path]] = write_single_beta_summary,
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.summary_writer = summary_writer

    def run(
        self,
        *,
        train_callable: Callable[..., Mapping[str, Any]],
        eval_callable: Callable[..., Mapping[str, Any]],
        sample_callable: Callable[..., Mapping[str, Any]],
        qubo_callable: Callable[..., Mapping[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ctx = dict(context or {})
        self.output_dir.mkdir(parents=True, exist_ok=True)

        steps: Dict[str, Mapping[str, Any]] = {}
        steps["train"] = train_callable(config=self.config, output_dir=self.output_dir, context=ctx)
        steps["eval"] = eval_callable(config=self.config, output_dir=self.output_dir, context=ctx)
        steps["sample"] = sample_callable(
            config=self.config, output_dir=self.output_dir, context=ctx
        )
        steps["qubo"] = qubo_callable(config=self.config, output_dir=self.output_dir, context=ctx)

        summary_payload = {
            "run_id": ctx.get("run_id"),
            "round_id": self.config.round_id,
            "metrics": {key: dict(value) for key, value in steps.items()},
            "notes": "SingleBeta workflow completed",
        }
        json_path, markdown_path = self.summary_writer(
            self.output_dir,
            summary_data=summary_payload,
        )

        return {
            "round_id": self.config.round_id,
            "steps": steps,
            "summary_paths": {
                "json": str(json_path),
                "markdown": str(markdown_path),
            },
        }
