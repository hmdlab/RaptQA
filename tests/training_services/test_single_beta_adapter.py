from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from selex_rbm.training.services.single_beta import (
    SingleBetaConfig,
    SingleBetaWorkflowAdapter,
    write_single_beta_summary,
)


def test_single_beta_adapter_runs_pipeline(tmp_path: Path) -> None:
    counts_dir = tmp_path / "counts"
    counts_dir.mkdir()

    config = SingleBetaConfig(
        round_id="round1",
        input_counts_path=counts_dir,
        output_suffix="round1",
        inherit_eval=True,
    )

    output_dir = tmp_path / "Result_round1"
    adapter = SingleBetaWorkflowAdapter(
        config=config,
        output_dir=output_dir,
        summary_writer=write_single_beta_summary,
    )

    call_order: List[str] = []

    def _train(**kwargs: Any) -> Dict[str, Any]:
        call_order.append("train")
        return {"train_loss": 0.1}

    def _eval(**kwargs: Any) -> Dict[str, Any]:
        call_order.append("eval")
        return {"eval_accuracy": 0.9}

    def _sample(**kwargs: Any) -> Dict[str, Any]:
        call_order.append("sample")
        return {"samples": 42}

    def _qubo(**kwargs: Any) -> Dict[str, Any]:
        call_order.append("qubo")
        return {"qubo_gap": 1.23}

    summary = adapter.run(
        train_callable=_train,
        eval_callable=_eval,
        sample_callable=_sample,
        qubo_callable=_qubo,
    )

    assert call_order == ["train", "eval", "sample", "qubo"]
    json_path = output_dir / "single_beta" / "single_beta_summary.json"
    markdown_path = output_dir / "single_beta" / "single_beta_summary.md"
    assert json_path.exists()
    assert markdown_path.exists()
    assert summary["round_id"] == "round1"
    assert "train" in summary["steps"]
