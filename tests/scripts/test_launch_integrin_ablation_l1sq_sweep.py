from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from scripts.analysis import launch_integrin_ablation_l1sq_sweep as launcher
from selex_rbm.models import MultiTemperatureRBM


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "config/reference/rapt3_prod.toml"


def _flatten(value: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    flattened: dict[tuple[str, ...], Any] = {}
    for key, item in value.items():
        path = (*prefix, str(key))
        if isinstance(item, Mapping):
            flattened.update(_flatten(item, path))
        else:
            flattened[path] = item
    return flattened


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _materialize_reference_job(
    training_root: Path,
    *,
    write_checkpoint: bool = True,
    checkpoint_bytes: bytes | None = None,
    checkpoint_case: str | None = None,
    write_record: bool = True,
) -> launcher.Job:
    root = training_root.resolve()
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    job = launcher.build_jobs(
        training_root=root,
        run_one=("reference", 123),
        classify=False,
    )[0]
    launcher.materialize_job_config(base, job)
    job.run_dir.mkdir(parents=True, exist_ok=True)
    if write_checkpoint:
        if checkpoint_bytes is not None:
            job.final_checkpoint.write_bytes(checkpoint_bytes)
        else:
            model = MultiTemperatureRBM(40, 4, 160, 4, 160)
            with torch.no_grad():
                model.W.clamp_(min=0)
                model.U.clamp_(min=0)
                if checkpoint_case == "negative_w":
                    model.W.reshape(-1)[0] = -0.1
                elif checkpoint_case == "negative_u":
                    model.U.reshape(-1)[0] = -0.1
            optimizer_state: dict[str, Any] = {
                "state": {0: {"step": torch.tensor(1.0)}},
                "param_groups": [{"params": [0]}],
            }
            scheduler_state: dict[str, Any] = {"last_epoch": 1}
            if checkpoint_case == "empty_optimizer":
                optimizer_state["state"] = {}
            elif checkpoint_case == "zero_optimizer_step":
                optimizer_state["state"] = {0: {"step": torch.tensor(0.0)}}
            elif checkpoint_case == "scheduler_not_advanced":
                scheduler_state["last_epoch"] = 0
            torch.save(
                {
                    "epoch": 19999,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer_state,
                    "scheduler_state_dict": scheduler_state,
                },
                job.final_checkpoint,
            )
    if write_record:
        record_path = root / "_job_records/reference/seed_123.json"
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "complete",
                    "job": job.label,
                    "condition": "reference",
                    "seed": 123,
                    "return_code": 0,
                    "config_path": str(job.config_path),
                    "config_size_bytes": job.config_path.stat().st_size,
                    "config_sha256": _sha256(job.config_path),
                    "final_checkpoint": {
                        "path": str(job.final_checkpoint),
                        "size_bytes": job.final_checkpoint.stat().st_size,
                        "sha256": _sha256(job.final_checkpoint),
                    },
                }
            ),
            encoding="utf-8",
        )
    return job


def test_fixed_contract_builds_eighty_jobs_in_canonical_paths(tmp_path: Path) -> None:
    jobs = launcher.build_jobs(training_root=tmp_path / "training")

    assert len(jobs) == 80
    assert {job.condition.condition_id for job in jobs} == set(launcher.CONDITION_IDS)
    assert {job.seed for job in jobs} == set(launcher.SEEDS)
    assert all(
        job.run_dir
        == (tmp_path / "training" / job.condition.condition_id / f"seed_{job.seed}").resolve()
        for job in jobs
    )
    assert all(job.action == launcher.Action.RUN for job in jobs)


def test_run_one_selects_exact_condition_and_seed(tmp_path: Path) -> None:
    jobs = launcher.build_jobs(
        training_root=tmp_path / "training",
        run_one=("l1sq_3e-4", 16180339),
    )

    assert len(jobs) == 1
    assert jobs[0].condition.condition_id == "l1sq_3e-4"
    assert jobs[0].seed == 16180339


@pytest.mark.parametrize("condition_id", launcher.CONDITION_IDS)
def test_generated_config_changes_only_authorized_fields(tmp_path: Path, condition_id: str) -> None:
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    job = launcher.build_jobs(
        training_root=tmp_path / "training",
        run_one=(condition_id, 123),
    )[0]

    generated = launcher.build_job_config(base, job)
    base_flat = _flatten(base)
    generated_flat = _flatten(generated)
    allowed = {
        ("runtime", "seed"),
        ("runtime", "device"),
        ("outputs", "output_dir"),
        ("main", "use_pcd"),
        ("main", "freeze_g"),
        ("main", "l1_square_lambda"),
    }

    all_paths = set(base_flat) | set(generated_flat)
    changed = {
        path
        for path in all_paths
        if path not in base_flat
        or path not in generated_flat
        or base_flat[path] != generated_flat[path]
    }
    assert changed <= allowed
    assert generated["runtime"]["seed"] == 123
    assert generated["runtime"]["device"] == "cuda:0"
    assert generated["runtime"]["resume"] is False
    assert generated["outputs"]["output_dir"] == str(job.run_dir)
    assert generated["main"]["use_pcd"] is job.condition.use_pcd
    assert generated["main"]["freeze_g"] is job.condition.freeze_g
    assert generated["main"]["l1_square_lambda"] == pytest.approx(job.condition.l1_square_lambda)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("weight_decay", 0.02),
        ("adam_beta1", 0.8),
        ("adam_beta2", 0.99),
        ("cycle_momentum", False),
        ("base_momentum", 0.75),
        ("max_momentum", 0.9),
        ("pct_start", 0.1),
        ("div_factor", 10.0),
        ("final_div_factor", 10.0),
        ("three_phase", True),
    ],
)
def test_optimizer_and_scheduler_drift_is_rejected(field: str, bad_value: Any) -> None:
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    drifted = copy.deepcopy(base)
    drifted["main"][field] = bad_value

    with pytest.raises(launcher.LaunchPlanError, match=field):
        launcher.validate_base_protocol(drifted)


def test_complete_checkpoint_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "training"
    _materialize_reference_job(root)

    job = launcher.build_jobs(
        training_root=root,
        run_one=("reference", 123),
    )[0]

    assert job.action == launcher.Action.SKIP_COMPLETE


@pytest.mark.parametrize(
    ("checkpoint_case", "match"),
    [
        ("empty_optimizer", "optimizer state is empty"),
        ("zero_optimizer_step", "optimizer step"),
        ("scheduler_not_advanced", "scheduler last_epoch"),
        ("negative_w", "model state 'W' contains negative values"),
        ("negative_u", "model state 'U' contains negative values"),
    ],
)
def test_final_checkpoint_rejects_missing_training_progress(
    tmp_path: Path,
    checkpoint_case: str,
    match: str,
) -> None:
    job = _materialize_reference_job(
        tmp_path / "training",
        checkpoint_case=checkpoint_case,
    )

    with pytest.raises(launcher.LaunchPlanError, match=match):
        launcher.validate_final_checkpoint(job.final_checkpoint, condition=job.condition)


def test_checkpoint_without_completion_record_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "training"
    _materialize_reference_job(root, write_record=False)

    with pytest.raises(launcher.LaunchPlanError, match="completion record"):
        launcher.build_jobs(
            training_root=root,
            run_one=("reference", 123),
        )


def test_corrupt_checkpoint_with_matching_record_fails_strict_load(tmp_path: Path) -> None:
    root = tmp_path / "training"
    _materialize_reference_job(
        root,
        checkpoint_bytes=b"not a PyTorch checkpoint",
    )

    with pytest.raises(launcher.LaunchPlanError, match="strictly load final checkpoint"):
        launcher.build_jobs(
            training_root=root,
            run_one=("reference", 123),
        )


def test_stale_completion_record_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "training"
    _materialize_reference_job(root)
    record_path = root / "_job_records/reference/seed_123.json"
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    payload["final_checkpoint"]["sha256"] = "0" * 64
    record_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="checkpoint SHA-256"):
        launcher.build_jobs(
            training_root=root,
            run_one=("reference", 123),
        )


@pytest.mark.parametrize("artifact_name", ["train.log", "checkpoint_epoch_999.pth"])
def test_incomplete_existing_run_fails_closed(tmp_path: Path, artifact_name: str) -> None:
    root = tmp_path / "training"
    run_dir = root / "reference/seed_123"
    run_dir.mkdir(parents=True)
    (run_dir / artifact_name).write_bytes(b"incomplete")

    with pytest.raises(launcher.LaunchPlanError, match="incomplete run directory"):
        launcher.build_jobs(
            training_root=root,
            run_one=("reference", 123),
        )


def test_zero_byte_final_checkpoint_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "training"
    run_dir = root / "reference/seed_123"
    run_dir.mkdir(parents=True)
    (run_dir / launcher.FINAL_CHECKPOINT).touch()

    with pytest.raises(launcher.LaunchPlanError, match="empty final checkpoint"):
        launcher.build_jobs(
            training_root=root,
            run_one=("reference", 123),
        )


def test_runtime_source_discovery_covers_every_local_training_module() -> None:
    observed = launcher.discover_runtime_source_files(REPO_ROOT)
    expected = tuple(
        sorted(
            {
                *(path.resolve() for path in (REPO_ROOT / "selex_rbm").rglob("*.py")),
                Path(launcher.__file__).resolve(),
            },
            key=str,
        )
    )

    assert observed == expected
    assert (REPO_ROOT / "selex_rbm/training/heuristics.py").resolve() in observed
    assert (REPO_ROOT / "selex_rbm/training/services/orchestrator.py").resolve() in observed


def test_previously_omitted_runtime_module_drift_is_detected(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    module = source_root / "selex_rbm/training/heuristics.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    records = launcher.hash_file_records(launcher.discover_runtime_source_files(source_root))

    module.write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="frozen input changed"):
        launcher.assert_file_records_unchanged(records)


def test_manifest_records_relevant_python_and_package_builds(tmp_path: Path) -> None:
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    jobs = launcher.build_jobs(training_root=tmp_path / "training", classify=False)

    contract = launcher.build_frozen_contract(
        source_root=REPO_ROOT,
        training_root=tmp_path / "training",
        base_config_path=BASE_CONFIG,
        base_config=base,
        python=Path(sys.executable),
        all_jobs=jobs,
    )

    runtime = contract["python_runtime"]
    assert Path(runtime["executable"]).resolve() == Path(sys.executable).resolve()
    assert Path(runtime["selex_rbm_module"]).is_relative_to(REPO_ROOT / "selex_rbm")
    assert set(runtime["packages"]) == set(launcher.RUNTIME_DISTRIBUTIONS)
    assert torch.__version__.startswith(runtime["packages"]["torch"])
    assert runtime["torch_cuda_build"]


def test_runtime_sources_are_rechecked_after_child_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training_root = (tmp_path / "training").resolve()
    runtime_source = tmp_path / "runtime.py"
    base_config = tmp_path / "base.toml"
    data_input = tmp_path / "counts.csv"
    cache = tmp_path / "cache.pt"
    for path, content in (
        (runtime_source, "VALUE = 1\n"),
        (base_config, "[runtime]\n"),
        (data_input, "sequence,count\n"),
        (cache, "cache"),
    ):
        path.write_text(content, encoding="utf-8")
    contract = {
        "base_config": launcher.hash_file_records((base_config,))[0],
        "runtime_sources": list(launcher.hash_file_records((runtime_source,))),
        "data_inputs": list(launcher.hash_file_records((data_input,))),
    }
    cache_record = launcher.hash_file_records((cache,))[0]
    condition = launcher.CONDITION_BY_ID["reference"]
    job = launcher.Job(
        condition=condition,
        seed=123,
        training_root=training_root,
        run_dir=training_root / "reference/seed_123",
        config_path=training_root / "_configs/reference/seed_123.toml",
        action=launcher.Action.RUN,
    )
    job.config_path.parent.mkdir(parents=True)
    job.config_path.write_text("[runtime]\nresume = false\n", encoding="utf-8")

    class MutatingProcess:
        def wait(self) -> int:
            runtime_source.write_text("VALUE = 2\n", encoding="utf-8")
            return 0

    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda *_args, **_kwargs: MutatingProcess(),
    )

    with pytest.raises(launcher.LaunchPlanError, match="frozen input changed"):
        launcher.run_job(
            job,
            gpu=0,
            worker_id=0,
            source_root=REPO_ROOT,
            python=Path(sys.executable),
            contract=contract,
            cache_record=cache_record,
            registry=launcher.ProcessRegistry(),
            events=launcher.EventLogger(training_root / "events.jsonl"),
        )


def test_gpu_workers_use_isolated_visible_device_and_logical_cuda_zero(
    tmp_path: Path,
) -> None:
    jobs = launcher.build_jobs(training_root=tmp_path / "training")
    workers = launcher.assign_workers(jobs, gpus=(0, 1), jobs_per_gpu=3)

    assert len(workers) == 6
    assert [worker.gpu for worker in workers] == [0, 0, 0, 1, 1, 1]
    assert sum(len(worker.jobs) for worker in workers) == 80

    command = launcher.training_command(
        jobs[0],
        python=Path(sys.executable),
    )
    environment = launcher.job_environment(gpu=1, base_environment={"PATH": "/bin"})

    assert "--resume" not in command
    assert command[command.index("--device") + 1] == "cuda:0"
    assert environment["CUDA_VISIBLE_DEVICES"] == "1"
    assert environment["PYTHONUNBUFFERED"] == "1"
    assert environment["PATH"] == "/bin"


def test_plan_only_is_default_and_does_not_create_training_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    training_root = tmp_path / "training"

    result = launcher.main(
        [
            "--training-root",
            str(training_root),
            "--source-root",
            str(REPO_ROOT),
            "--run-one",
            "freeze_g",
            "456",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "PLAN-ONLY" in output
    assert "freeze_g/seed_456" in output
    assert "CUDA_VISIBLE_DEVICES=0" in output
    assert not training_root.exists()


def test_materialized_config_is_idempotent_but_never_overwritten(
    tmp_path: Path,
) -> None:
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    job = launcher.build_jobs(
        training_root=tmp_path / "training",
        run_one=("cd2", 789),
    )[0]

    path = launcher.materialize_job_config(base, job)
    original = path.read_text(encoding="utf-8")
    assert launcher.materialize_job_config(base, job) == path

    path.write_text(original + "# tampered\n", encoding="utf-8")
    with pytest.raises(launcher.LaunchPlanError, match="generated config differs"):
        launcher.materialize_job_config(base, job)


def test_manifest_is_idempotent_and_rejects_protocol_change(tmp_path: Path) -> None:
    root = tmp_path / "training"
    contract = {"conditions": list(launcher.CONDITION_IDS), "seeds": list(launcher.SEEDS)}

    with launcher.root_launch_lock(root):
        path = launcher.ensure_run_manifest(root, contract)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 2
        assert payload["contract"] == contract
        assert launcher.ensure_run_manifest(root, contract) == path

        with pytest.raises(launcher.LaunchPlanError, match="manifest contract differs"):
            launcher.ensure_run_manifest(root, {"conditions": []})


def test_first_worker_failure_stops_active_peers_before_executor_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = launcher.build_jobs(training_root=tmp_path / "training")[:2]
    workers = launcher.assign_workers(jobs, gpus=(0, 1), jobs_per_gpu=1)
    peer_started = threading.Event()
    peer_stopped = threading.Event()
    peer_timed_out: list[bool] = []

    class FakeRegistry:
        def terminate_all(self) -> None:
            peer_stopped.set()

    def fake_execute_worker(worker: launcher.WorkerPlan, **_: Any) -> None:
        if worker.worker_id == 0:
            peer_started.set()
            peer_timed_out.append(not peer_stopped.wait(timeout=0.5))
            return
        assert peer_started.wait(timeout=0.5)
        raise launcher.LaunchPlanError("injected worker failure")

    monkeypatch.setattr(launcher, "ProcessRegistry", FakeRegistry)
    monkeypatch.setattr(launcher, "execute_worker", fake_execute_worker)

    with pytest.raises(launcher.LaunchPlanError, match="injected worker failure"):
        launcher.execute_workers(
            workers,
            source_root=REPO_ROOT,
            python=Path(sys.executable),
            contract={},
            cache_record={},
            training_root=tmp_path / "training",
        )

    assert peer_stopped.is_set()
    assert peer_timed_out == [False]
