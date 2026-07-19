from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.analysis import launch_potts_pcd_paper_runs as launcher
from tests.scripts.test_aggregate_potts_pcd_results import _make_complete_fixture


def _target_map_file(tmp_path: Path) -> Path:
    payload = {}
    for dataset in launcher.DATASET_ORDER:
        canonical = launcher.CANONICAL_TARGETS[dataset]
        data_dir = tmp_path / "inputs" / dataset / "counts"
        data_dir.mkdir(parents=True)
        split_json = tmp_path / "inputs" / dataset / "split_info.json"
        split_json.write_text("{}\n", encoding="utf-8")
        payload[dataset] = {
            **canonical,
            "data_dir": str(data_dir),
            "split_json": str(split_json),
        }
    path = tmp_path / "target_map.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _targets(tmp_path: Path) -> dict[str, launcher.TargetConfig]:
    source_root = Path(__file__).resolve().parents[2]
    return launcher.load_target_map(_target_map_file(tmp_path), source_root=source_root)


def test_fixed_protocol_builds_thirty_jobs_and_six_workers(tmp_path: Path) -> None:
    raw_root = tmp_path / "production-root"
    jobs = launcher.build_jobs(targets=_targets(tmp_path), raw_output_root=raw_root)
    workers = launcher.assign_workers(jobs, gpus=[0, 1], slots_per_gpu=3)

    assert len(jobs) == 30
    assert {job.seed for job in jobs} == set(launcher.SEEDS)
    assert {job.target.dataset for job in jobs} == set(launcher.DATASET_ORDER)
    assert all(job.action == launcher.Action.TRAIN_AND_EVALUATE for job in jobs)
    assert len(workers) == 6
    assert [worker.gpu for worker in workers] == [0, 0, 0, 1, 1, 1]
    assert all(len(worker.jobs) == 5 for worker in workers)
    assert not raw_root.exists()


def test_training_command_requires_weighting_jg_and_resume(tmp_path: Path) -> None:
    target = _targets(tmp_path)["RAPT3"]
    raw_root = tmp_path / "raw"
    run_dir = raw_root / "RAPT3" / "seed_123"
    run_dir.mkdir(parents=True)
    (run_dir / "checkpoint_epoch_4999.pth").write_bytes(b"partial")
    job = launcher.classify_job(target=target, seed=123, raw_output_root=raw_root)

    command = launcher.training_command(
        job,
        gpu=1,
        python=Path(sys.executable),
        train_script=Path("train_potts_pcd.py"),
    )

    assert job.action == launcher.Action.TRAIN_AND_EVALUATE
    assert job.resume_training is True
    assert command[command.index("--sampling-strategy") + 1] == "count_weighted"
    assert "--include-g-couplings" in command
    assert "--resume" in command
    assert command[command.index("--device") + 1] == "cuda:1"
    assert command[command.index("--checkpoint-interval") + 1] == "5000"


def test_final_checkpoint_is_evaluated_without_retraining(tmp_path: Path) -> None:
    target = _targets(tmp_path)["RAPT4"]
    raw_root = tmp_path / "raw"
    run_dir = raw_root / "RAPT4" / "seed_456"
    run_dir.mkdir(parents=True)
    (run_dir / "checkpoint_epoch_19999.pth").write_bytes(b"complete")

    job = launcher.classify_job(target=target, seed=456, raw_output_root=raw_root)
    command = launcher.evaluation_command(
        job,
        gpu=0,
        python=Path(sys.executable),
        eval_script=Path("eval_potts_pcd.py"),
    )

    assert job.action == launcher.Action.EVALUATE
    assert command[command.index("--target") + 1] == "hFGF9"
    assert command[command.index("--dataset") + 1] == "RAPT4"
    assert command[command.index("--training-seed") + 1] == "456"
    assert command[command.index("--expected-n") + 1] == "79"
    assert command[command.index("--eval-seed") + 1] == "1234"
    assert command[command.index("--nll-per-sequence-output") + 1].endswith("nll_per_sequence.csv")
    assert command[command.index("--reconstruction-per-sequence-output") + 1].endswith(
        "reconstruction_per_sequence.csv"
    )
    assert "--per-sequence-output" not in command


def test_valid_complete_evaluation_is_skipped(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path, dataset="RAPT1")
    target = launcher.TargetConfig(
        dataset="RAPT1",
        target="TG2",
        data_dir=tmp_path / "inputs/RAPT1",
        split_json=tmp_path / "inputs/RAPT1/split_info.json",
        final_round=8,
        expected_n=58,
    )

    job = launcher.classify_job(target=target, seed=789, raw_output_root=raw_root)

    assert job.action == launcher.Action.SKIP


def test_tampered_complete_evaluation_fails_instead_of_skipping(tmp_path: Path) -> None:
    raw_root = _make_complete_fixture(tmp_path, dataset="RAPT1")
    target = launcher.TargetConfig(
        dataset="RAPT1",
        target="TG2",
        data_dir=tmp_path / "inputs/RAPT1",
        split_json=tmp_path / "inputs/RAPT1/split_info.json",
        final_round=8,
        expected_n=58,
    )
    source = raw_root / "RAPT1" / "seed_789" / "nll_per_sequence.csv"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="SHA-256 mismatch"):
        launcher.classify_job(target=target, seed=789, raw_output_root=raw_root)


def test_malformed_existing_evaluation_fails_instead_of_overwriting(tmp_path: Path) -> None:
    target = _targets(tmp_path)["RAPT3"]
    raw_root = tmp_path / "raw"
    run_dir = raw_root / "RAPT3" / "seed_123"
    run_dir.mkdir(parents=True)
    (run_dir / "eval_result.json").write_text('{"dataset":"RAPT1"}', encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="schema.*mismatch"):
        launcher.classify_job(target=target, seed=123, raw_output_root=raw_root)


def test_default_cli_is_dry_run_and_does_not_create_output(tmp_path: Path, capsys) -> None:
    raw_root = tmp_path / "production-root"
    source_root = Path(__file__).resolve().parents[2]

    result = launcher.main(
        [
            "--raw-output-root",
            str(raw_root),
            "--source-root",
            str(source_root),
            "--target-map",
            str(_target_map_file(tmp_path)),
            "--python",
            sys.executable,
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "DRY-RUN: workers=6, jobs=30, train=30" in output
    assert "--sampling-strategy count_weighted" in output
    assert "--include-g-couplings" in output
    assert not raw_root.exists()


def test_target_map_rejects_noncanonical_pair(tmp_path: Path) -> None:
    path = _target_map_file(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["RAPT3"]["target"] = "TG2"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="RAPT3.target mismatch"):
        launcher.load_target_map(path, source_root=Path(__file__).resolve().parents[2])


def test_root_lock_rejects_concurrent_launcher(tmp_path: Path) -> None:
    raw_root = tmp_path / "production-root"

    with launcher.root_launch_lock(raw_root):
        with pytest.raises(launcher.LaunchPlanError, match="already locked"):
            with launcher.root_launch_lock(raw_root):
                pass


def test_frozen_file_hash_detects_midrun_change(tmp_path: Path) -> None:
    source = tmp_path / "train.py"
    source.write_text("before\n", encoding="utf-8")
    records = launcher.hash_file_records([source])
    source.write_text("after\n", encoding="utf-8")

    with pytest.raises(launcher.LaunchPlanError, match="changed after launch"):
        launcher.assert_file_records_unchanged(records)


def test_manifest_records_owner_and_rejects_contract_change(tmp_path: Path) -> None:
    raw_root = tmp_path / "production-root"
    contract = {"protocol": {"seeds": list(launcher.SEEDS)}}

    with launcher.root_launch_lock(raw_root):
        manifest = launcher.ensure_run_manifest(raw_root, contract)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        assert payload["created_by"]["pid"] > 0
        assert payload["created_by"]["hostname"]
        assert payload["created_at_utc"]
        assert launcher.ensure_run_manifest(raw_root, contract) == manifest
        with pytest.raises(launcher.LaunchPlanError, match="manifest differs"):
            launcher.ensure_run_manifest(raw_root, {"protocol": {"seeds": []}})


def test_manifest_refuses_untracked_existing_artifacts(tmp_path: Path) -> None:
    raw_root = tmp_path / "production-root"
    raw_root.mkdir()
    (raw_root / "untracked.txt").write_text("do not overwrite\n", encoding="utf-8")

    with launcher.root_launch_lock(raw_root):
        with pytest.raises(launcher.LaunchPlanError, match="no frozen manifest"):
            launcher.ensure_run_manifest(raw_root, {"protocol": {}})


def test_runtime_source_manifest_covers_model_ais_and_data_modules() -> None:
    required = {
        "selex_rbm/baselines/potts_dca.py",
        "selex_rbm/baselines/potts_dca_ais.py",
        "selex_rbm/models.py",
        "selex_rbm/data/__init__.py",
        "selex_rbm/data/shared.py",
    }

    assert required <= set(launcher.RUNTIME_SOURCE_FILES)


def test_process_registry_terminates_active_child() -> None:
    registry = launcher.ProcessRegistry()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    registry.register(process)

    registry.terminate_all()

    assert process.poll() is not None


def test_partial_directory_without_checkpoint_is_archived_for_safe_restart(
    tmp_path: Path,
) -> None:
    target = _targets(tmp_path)["RAPT3"]
    raw_root = tmp_path / "raw"
    run_dir = raw_root / "RAPT3" / "seed_123"
    run_dir.mkdir(parents=True)
    (run_dir / "train.log").write_text("interrupted before checkpoint\n", encoding="utf-8")

    job = launcher.classify_job(target=target, seed=123, raw_output_root=raw_root)

    assert job.action == launcher.Action.TRAIN_AND_EVALUATE
    assert job.restart_without_checkpoint is True
    archive = launcher.archive_partial_run(job, raw_output_root=raw_root)
    assert archive is not None and archive.is_dir()
    assert (archive / "train.log").is_file()
    assert not run_dir.exists()


def test_aggregate_all_targets_invokes_fail_closed_aggregator(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, bool]] = []

    def fake_aggregate_dataset(*, raw_root, dataset, output_root, overwrite):
        assert raw_root == tmp_path
        assert output_root == tmp_path / "aggregates"
        calls.append((dataset, overwrite))
        return output_root / dataset

    monkeypatch.setattr(launcher.aggregate, "aggregate_dataset", fake_aggregate_dataset)

    outputs = launcher.aggregate_all_targets(tmp_path)

    assert calls == [(dataset, True) for dataset in launcher.DATASET_ORDER]
    assert outputs == tuple(tmp_path / "aggregates" / dataset for dataset in launcher.DATASET_ORDER)
