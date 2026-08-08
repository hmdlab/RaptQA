#!/usr/bin/env python3
"""Plan or launch the fixed three-target Potts-PCD paper computation.

Safety properties
-----------------
* Dry-run is the default; production processes start only with ``--execute``.
* The output root is always supplied explicitly.
* Exactly two GPUs with three persistent workers per GPU are the defaults.
* A valid evaluation is skipped, a final checkpoint is evaluated, and an
  interrupted training run is resumed from its latest checkpoint.
* Commands are executed without a shell and each run has separate logs.
* A root lock prevents duplicate launchers; a frozen manifest pins code, data,
  and the complete protocol across multi-day execution and resume.
* All three ten-seed aggregates are validated before successful completion.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

if __package__:
    from . import aggregate_potts_pcd_results as aggregate
else:
    import aggregate_potts_pcd_results as aggregate


SEEDS = aggregate.SEEDS
DATASET_ORDER = ("RAPT3", "RAPT4", "RAPT1")
CANONICAL_TARGETS = {
    "RAPT3": {"target": "Integrin", "final_round": 6, "expected_n": 69},
    "RAPT4": {"target": "hFGF9", "final_round": 6, "expected_n": 79},
    "RAPT1": {"target": "TG2", "final_round": 8, "expected_n": 58},
}
MANIFEST_SCHEMA_VERSION = 1
LOCK_FILENAME = ".potts_pcd_launch.lock"
MANIFEST_FILENAME = "potts_pcd_run_manifest.json"
RUNTIME_SOURCE_FILES = (
    "selex_rbm/baselines/potts_dca.py",
    "selex_rbm/baselines/potts_dca_ais.py",
    "selex_rbm/models.py",
    "selex_rbm/utils.py",
    "selex_rbm/data/__init__.py",
    "selex_rbm/data/augmented_dataset.py",
    "selex_rbm/data/struct_features.py",
    "selex_rbm/data/shared.py",
)


class LaunchPlanError(RuntimeError):
    """Raised when a launch plan is unsafe or internally inconsistent."""


class Action(str, Enum):
    SKIP = "skip-complete"
    EVALUATE = "evaluate-existing-checkpoint"
    TRAIN_AND_EVALUATE = "train-and-evaluate"


@dataclass(frozen=True)
class TargetConfig:
    dataset: str
    target: str
    data_dir: Path
    split_json: Path
    final_round: int
    expected_n: int


@dataclass(frozen=True)
class Job:
    target: TargetConfig
    seed: int
    run_dir: Path
    action: Action
    resume_training: bool
    restart_without_checkpoint: bool = False


@dataclass(frozen=True)
class WorkerPlan:
    worker_id: int
    gpu: int
    jobs: tuple[Job, ...]


class ProcessRegistry:
    """Track child processes so a failed worker can stop its peers promptly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[Any]] = set()
        self._stopping = False

    def register(self, process: subprocess.Popen[Any]) -> None:
        with self._lock:
            stopping = self._stopping
            if not stopping:
                self._processes.add(process)
                return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise LaunchPlanError("launcher is stopping; refusing to start another child")

    def unregister(self, process: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.discard(process)

    def terminate_all(self) -> None:
        with self._lock:
            self._stopping = True
            processes = tuple(self._processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            if process.poll() is not None:
                continue
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LaunchPlanError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_file_records(paths: Sequence[Path]) -> tuple[dict[str, Any], ...]:
    """Freeze ordered path, size, and SHA-256 records for immutable run inputs."""

    records: list[dict[str, Any]] = []
    for raw_path in sorted((Path(path).expanduser().resolve() for path in paths), key=str):
        _require(raw_path.is_file(), f"cannot freeze missing file: {raw_path}")
        records.append(
            {
                "path": str(raw_path),
                "size": raw_path.stat().st_size,
                "sha256": _sha256_file(raw_path),
            }
        )
    return tuple(records)


def assert_file_records_unchanged(records: Sequence[Mapping[str, Any]]) -> None:
    """Fail if any frozen file has disappeared or changed since launch."""

    for record in records:
        path = Path(str(record.get("path", ""))).expanduser().resolve()
        expected_sha = str(record.get("sha256", ""))
        expected_size = int(record.get("size", -1))
        _require(path.is_file(), f"frozen file disappeared after launch: {path}")
        actual_size = path.stat().st_size
        actual_sha = _sha256_file(path)
        _require(
            actual_size == expected_size and actual_sha == expected_sha,
            f"frozen file changed after launch: {path}",
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@contextmanager
def root_launch_lock(raw_output_root: Path) -> Iterator[None]:
    """Hold an OS-released exclusive lock for one production output root."""

    root = Path(raw_output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / LOCK_FILENAME
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "owner metadata unavailable"
            raise LaunchPlanError(f"output root is already locked: {root}; {owner}") from exc
        owner = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(owner, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _target_input_paths(target: TargetConfig) -> tuple[Path, ...]:
    count_files = tuple(sorted(target.data_dir.glob("*.csv")))
    _require(bool(count_files), f"no count CSV files found for {target.dataset}")
    cache = target.data_dir / ".rna_seq_beta_cache_v1.pt"
    derived_inputs = (cache,) if cache.is_file() else ()
    return (*count_files, *derived_inputs, target.split_json)


def build_frozen_contract(
    *,
    targets: Mapping[str, TargetConfig],
    source_root: Path,
    python: Path,
    train_script: Path,
    eval_script: Path,
) -> dict[str, Any]:
    """Build the immutable protocol, code, and data contract for a production root."""

    launcher_script = Path(__file__).resolve()
    aggregate_script = Path(aggregate.__file__).resolve()
    runtime_sources = [source_root / relative for relative in RUNTIME_SOURCE_FILES]
    scripts = hash_file_records(
        [
            launcher_script,
            aggregate_script,
            train_script.resolve(),
            eval_script.resolve(),
            *runtime_sources,
        ]
    )
    target_records: dict[str, Any] = {}
    for dataset in DATASET_ORDER:
        target = targets[dataset]
        target_records[dataset] = {
            "target": target.target,
            "data_dir": str(target.data_dir),
            "split_json": str(target.split_json),
            "final_round": target.final_round,
            "expected_n": target.expected_n,
            "inputs": list(hash_file_records(_target_input_paths(target))),
        }
    return {
        "source_root": str(source_root.resolve()),
        "python": {"path": str(python.resolve()), "version": sys.version},
        "scripts": list(scripts),
        "targets": target_records,
        "protocol": {
            "datasets": list(DATASET_ORDER),
            "training_seeds": list(SEEDS),
            "training": dict(aggregate.EXPECTED_TRAINING_CONFIG),
            "evaluation": {
                "rc_threshold": aggregate.RC_THRESHOLD,
                "eval_seed": aggregate.EXPECTED_EVALUATION_SEED,
                "reconstruction_samples": 50,
                "nll_selection": "final_round_test_rc_threshold",
                "reconstruction_selection": "final_round_top_n_test_by_read_count",
                "reconstruction_top_n": 200,
                "reconstruction_sort": "read_count_desc_final_csv_order",
                "ais": dict(aggregate.EXPECTED_AIS),
            },
            "gpus": [0, 1],
            "slots_per_gpu": 3,
        },
    }


def ensure_run_manifest(raw_output_root: Path, contract: Mapping[str, Any]) -> Path:
    """Create a frozen manifest once, or verify an existing one exactly."""

    root = Path(raw_output_root).expanduser().resolve()
    manifest_path = root / MANIFEST_FILENAME
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LaunchPlanError(f"cannot read run manifest: {manifest_path}") from exc
        _require(
            existing.get("schema_version") == MANIFEST_SCHEMA_VERSION, "manifest schema mismatch"
        )
        _require(
            existing.get("contract") == contract, "frozen run manifest differs from current inputs"
        )
        return manifest_path

    unexplained = [
        path for path in root.iterdir() if path.name not in {LOCK_FILENAME, MANIFEST_FILENAME}
    ]
    _require(
        not unexplained,
        f"output root contains artifacts but no frozen manifest: {root}",
    )
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "created_by": {"pid": os.getpid(), "hostname": socket.gethostname()},
        "contract": contract,
    }
    _atomic_write_json(manifest_path, payload)
    return manifest_path


def assert_frozen_contract_unchanged(
    contract: Mapping[str, Any], *, dataset: str | None = None
) -> None:
    assert_file_records_unchanged(contract["scripts"])
    datasets = (dataset,) if dataset is not None else DATASET_ORDER
    for name in datasets:
        assert_file_records_unchanged(contract["targets"][name]["inputs"])


def canonical_target_map(source_root: Path) -> dict[str, TargetConfig]:
    """Build the canonical local target map without manuscript-relative paths."""

    source_root = source_root.expanduser().resolve()
    raw: dict[str, dict[str, Any]] = {
        "RAPT3": {
            **CANONICAL_TARGETS["RAPT3"],
            "data_dir": source_root / "selex_data/RAPT3/processed/counts",
            "split_json": source_root / "selex_data/RAPT3/metadata/split_info.json",
        },
        "RAPT4": {
            **CANONICAL_TARGETS["RAPT4"],
            "data_dir": source_root / "selex_data/RAPT4/processed/counts",
            "split_json": source_root / "selex_data/RAPT4/metadata/split_info.json",
        },
        "RAPT1": {
            **CANONICAL_TARGETS["RAPT1"],
            "data_dir": source_root / "selex_data/RAPT1/processed/counts",
            "split_json": source_root / "selex_data/RAPT1/metadata/split_info.json",
        },
    }
    return _normalise_target_map(raw)


def _normalise_target_map(raw: Mapping[str, Any]) -> dict[str, TargetConfig]:
    _require(set(raw) == set(DATASET_ORDER), f"target map must contain exactly {DATASET_ORDER}")
    configs: dict[str, TargetConfig] = {}
    for dataset in DATASET_ORDER:
        value = raw[dataset]
        _require(isinstance(value, Mapping), f"target map {dataset} must be an object")
        canonical = CANONICAL_TARGETS[dataset]
        target = str(value.get("target", ""))
        final_round = int(value.get("final_round", -1))
        expected_n = int(value.get("expected_n", -1))
        _require(target == canonical["target"], f"target map {dataset}.target mismatch")
        _require(
            final_round == canonical["final_round"], f"target map {dataset}.final_round mismatch"
        )
        _require(expected_n == canonical["expected_n"], f"target map {dataset}.expected_n mismatch")
        data_dir = Path(str(value.get("data_dir", ""))).expanduser().resolve()
        split_json = Path(str(value.get("split_json", ""))).expanduser().resolve()
        _require(data_dir.is_dir(), f"target map {dataset}.data_dir is missing: {data_dir}")
        _require(split_json.is_file(), f"target map {dataset}.split_json is missing: {split_json}")
        configs[dataset] = TargetConfig(
            dataset=dataset,
            target=target,
            data_dir=data_dir,
            split_json=split_json,
            final_round=final_round,
            expected_n=expected_n,
        )
    return configs


def load_target_map(path: Path | None, *, source_root: Path) -> dict[str, TargetConfig]:
    if path is None:
        return canonical_target_map(source_root)
    path = path.expanduser().resolve()
    _require(path.is_file(), f"target map file is missing: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaunchPlanError(f"cannot read target map {path}: {exc}") from exc
    _require(isinstance(raw, Mapping), "target map root must be an object")
    return _normalise_target_map(raw)


def _validate_completed_eval(path: Path, *, target: TargetConfig, seed: int) -> None:
    try:
        result = aggregate.validate_seed_result(path, dataset=target.dataset, expected_seed=seed)
    except aggregate.AggregationError as exc:
        raise LaunchPlanError(f"existing evaluation failed strict validation: {exc}") from exc
    _require(
        result.payload.get("target") == target.target,
        f"existing evaluation target mismatch: {path}",
    )
    _require(
        Path(result.split["path"]) == target.split_json.resolve(),
        f"existing evaluation split differs from launch target: {path}",
    )
    _require(
        all(
            Path(record["path"]).parent == target.data_dir.resolve()
            for record in result.count_files
        ),
        f"existing evaluation data directory differs from launch target: {path}",
    )


def _validate_partial_config(path: Path, *, target: TargetConfig, seed: int, run_dir: Path) -> None:
    if not path.exists():
        return
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaunchPlanError(f"cannot validate interrupted-run config: {path}") from exc
    _require(isinstance(config, Mapping), f"interrupted-run config is not an object: {path}")
    expected = {
        "dataset": target.dataset,
        "seed": seed,
        "data_dir": str(target.data_dir),
        "split_json": str(target.split_json),
        "output_dir": str(run_dir),
        **aggregate.EXPECTED_TRAINING_CONFIG,
    }
    for key, value in expected.items():
        actual = config.get(key)
        if key in {"data_dir", "split_json", "output_dir"} and isinstance(actual, str):
            matches = Path(actual).expanduser().resolve() == Path(str(value)).expanduser().resolve()
        else:
            matches = actual == value
        _require(matches, f"interrupted-run config mismatch for {key}: {path}")
    device = config.get("device")
    cuda_device = isinstance(device, str) and (
        device == "cuda" or (device.startswith("cuda:") and device.removeprefix("cuda:").isdigit())
    )
    _require(
        cuda_device,
        f"interrupted-run config is not CUDA: {path}",
    )


def classify_job(*, target: TargetConfig, seed: int, raw_output_root: Path) -> Job:
    run_dir = raw_output_root / target.dataset / f"seed_{seed}"
    eval_path = run_dir / "eval_result.json"
    final_checkpoint = run_dir / "checkpoint_epoch_19999.pth"
    if eval_path.exists():
        _validate_completed_eval(eval_path, target=target, seed=seed)
        return Job(target, seed, run_dir, Action.SKIP, False, False)
    if final_checkpoint.is_file():
        return Job(target, seed, run_dir, Action.EVALUATE, False, False)

    intermediate = sorted(run_dir.glob("checkpoint_epoch_*.pth")) if run_dir.is_dir() else []
    training_result = run_dir / "result.json"
    _require(
        not training_result.exists(),
        f"training result exists without final checkpoint: {training_result}",
    )
    restart_without_checkpoint = False
    if run_dir.is_dir() and not intermediate:
        partial_entries = tuple(run_dir.iterdir())
        if partial_entries:
            _validate_partial_config(
                run_dir / "config.json", target=target, seed=seed, run_dir=run_dir
            )
            restart_without_checkpoint = True
    return Job(
        target,
        seed,
        run_dir,
        Action.TRAIN_AND_EVALUATE,
        bool(intermediate),
        restart_without_checkpoint,
    )


def archive_partial_run(job: Job, *, raw_output_root: Path) -> Path | None:
    """Move a no-checkpoint partial run aside before a clean, auditable restart."""

    if not job.restart_without_checkpoint:
        return None
    _require(job.run_dir.is_dir(), f"partial run directory disappeared: {job.run_dir}")
    _require(
        not any(job.run_dir.glob("checkpoint_epoch_*.pth")),
        f"refusing to archive a run that now contains a checkpoint: {job.run_dir}",
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = (
        raw_output_root
        / "_interrupted_no_checkpoint"
        / job.target.dataset
        / f"seed_{job.seed}_{stamp}_pid{os.getpid()}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    os.replace(job.run_dir, archive)
    print(f"[ARCHIVE] Preserved no-checkpoint partial run: {archive}")
    return archive


def build_jobs(
    *,
    targets: Mapping[str, TargetConfig],
    raw_output_root: Path,
) -> tuple[Job, ...]:
    jobs: list[Job] = []
    for seed in SEEDS:
        for dataset in DATASET_ORDER:
            jobs.append(
                classify_job(
                    target=targets[dataset],
                    seed=seed,
                    raw_output_root=raw_output_root,
                )
            )
    return tuple(jobs)


def assign_workers(
    jobs: Sequence[Job],
    *,
    gpus: Sequence[int],
    slots_per_gpu: int,
) -> tuple[WorkerPlan, ...]:
    _require(bool(gpus), "at least one GPU is required")
    _require(len(set(gpus)) == len(gpus), "GPU indices must be unique")
    _require(slots_per_gpu > 0, "slots_per_gpu must be positive")
    worker_gpus = [int(gpu) for gpu in gpus for _ in range(slots_per_gpu)]
    buckets: list[list[Job]] = [[] for _ in worker_gpus]
    for index, job in enumerate(jobs):
        buckets[index % len(worker_gpus)].append(job)
    return tuple(
        WorkerPlan(worker_id=index, gpu=gpu, jobs=tuple(buckets[index]))
        for index, gpu in enumerate(worker_gpus)
    )


def training_command(
    job: Job,
    *,
    gpu: int,
    python: Path,
    train_script: Path,
) -> list[str]:
    command = [
        str(python),
        str(train_script),
        "--dataset",
        job.target.dataset,
        "--data-dir",
        str(job.target.data_dir),
        "--split-json",
        str(job.target.split_json),
        "--seed",
        str(job.seed),
        "--device",
        f"cuda:{gpu}",
        "--epochs",
        "20000",
        "--batch-size",
        "65536",
        "--lr",
        "0.0001",
        "--cd-steps",
        "2",
        "--l2-lambda",
        "0.001",
        "--sampling-strategy",
        "count_weighted",
        "--include-g-couplings",
        "--checkpoint-interval",
        "5000",
        "--output-dir",
        str(job.run_dir),
    ]
    if job.resume_training:
        command.append("--resume")
    return command


def evaluation_command(
    job: Job,
    *,
    gpu: int,
    python: Path,
    eval_script: Path,
) -> list[str]:
    return [
        str(python),
        str(eval_script),
        "--target",
        job.target.target,
        "--dataset",
        job.target.dataset,
        "--training-seed",
        str(job.seed),
        "--data-dir",
        str(job.target.data_dir),
        "--split-json",
        str(job.target.split_json),
        "--checkpoint",
        str(job.run_dir / "checkpoint_epoch_19999.pth"),
        "--output",
        str(job.run_dir / "eval_result.json"),
        "--nll-per-sequence-output",
        str(job.run_dir / "nll_per_sequence.csv"),
        "--reconstruction-per-sequence-output",
        str(job.run_dir / "reconstruction_per_sequence.csv"),
        "--device",
        f"cuda:{gpu}",
        "--final-round",
        str(job.target.final_round),
        "--rc-threshold",
        "5",
        "--expected-n",
        str(job.target.expected_n),
        "--eval-seed",
        "1234",
        "--recon-samples",
        "50",
        "--ais-chains",
        "128",
        "--ais-intermediates",
        "1000",
        "--ais-gibbs",
        "2",
        "--ais-alpha",
        "4",
    ]


def _run_command(
    command: Sequence[str],
    *,
    log_path: Path,
    cwd: Path,
    registry: ProcessRegistry,
) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {shlex.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        registry.register(process)
        try:
            returncode = process.wait()
        finally:
            registry.unregister(process)
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, list(command))


def execute_worker(
    worker: WorkerPlan,
    *,
    python: Path,
    train_script: Path,
    eval_script: Path,
    source_root: Path,
    raw_output_root: Path,
    frozen_contract: Mapping[str, Any],
    registry: ProcessRegistry,
    stop_event: threading.Event,
) -> None:
    for job in worker.jobs:
        if stop_event.is_set():
            return
        if job.action == Action.SKIP:
            continue
        try:
            assert_frozen_contract_unchanged(frozen_contract, dataset=job.target.dataset)
            archive_partial_run(job, raw_output_root=raw_output_root)
            job.run_dir.mkdir(parents=True, exist_ok=True)
            if job.action == Action.TRAIN_AND_EVALUATE:
                _run_command(
                    training_command(job, gpu=worker.gpu, python=python, train_script=train_script),
                    log_path=job.run_dir / "train.log",
                    cwd=source_root,
                    registry=registry,
                )
            assert_frozen_contract_unchanged(frozen_contract, dataset=job.target.dataset)
            _run_command(
                evaluation_command(job, gpu=worker.gpu, python=python, eval_script=eval_script),
                log_path=job.run_dir / "eval.log",
                cwd=source_root,
                registry=registry,
            )
        except Exception:
            stop_event.set()
            registry.terminate_all()
            raise


def _print_plan(
    workers: Sequence[WorkerPlan],
    *,
    python: Path,
    train_script: Path,
    eval_script: Path,
) -> None:
    counts = {action: 0 for action in Action}
    for worker in workers:
        for job in worker.jobs:
            counts[job.action] += 1
    print(
        "DRY-RUN: "
        f"workers={len(workers)}, jobs={sum(counts.values())}, "
        f"train={counts[Action.TRAIN_AND_EVALUATE]}, "
        f"eval_only={counts[Action.EVALUATE]}, skip={counts[Action.SKIP]}"
    )
    for worker in workers:
        print(f"\n# worker={worker.worker_id} gpu={worker.gpu}")
        for job in worker.jobs:
            print(
                f"[{job.action.value}] {job.target.target}/{job.target.dataset} "
                f"seed={job.seed} dir={job.run_dir}"
                + (" restart=archive-no-checkpoint" if job.restart_without_checkpoint else "")
            )
            if job.action == Action.TRAIN_AND_EVALUATE:
                print(
                    "  TRAIN "
                    + shlex.join(
                        training_command(
                            job,
                            gpu=worker.gpu,
                            python=python,
                            train_script=train_script,
                        )
                    )
                )
            if job.action != Action.SKIP:
                print(
                    "  EVAL  "
                    + shlex.join(
                        evaluation_command(
                            job,
                            gpu=worker.gpu,
                            python=python,
                            eval_script=eval_script,
                        )
                    )
                )


def aggregate_all_targets(raw_output_root: Path) -> tuple[Path, ...]:
    """Run the three fail-closed 10/10 aggregations after every worker succeeds."""

    root = Path(raw_output_root).expanduser().resolve()
    outputs: list[Path] = []
    for dataset in DATASET_ORDER:
        try:
            output = aggregate.aggregate_dataset(
                raw_root=root,
                dataset=dataset,
                output_root=root / "aggregates",
                overwrite=True,
            )
        except aggregate.AggregationError as exc:
            raise LaunchPlanError(f"final {dataset} aggregation failed: {exc}") from exc
        outputs.append(output)
    return tuple(outputs)


def build_parser() -> argparse.ArgumentParser:
    source_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-output-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=source_root)
    parser.add_argument(
        "--target-map",
        type=Path,
        default=None,
        help="Optional JSON override; otherwise use the canonical local target map.",
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--slots-per-gpu", type=int, default=3)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Start production processes. Without this flag the command is dry-run only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        source_root = args.source_root.expanduser().resolve()
        python = args.python.expanduser().resolve()
        raw_output_root = args.raw_output_root.expanduser().resolve()
        train_script = source_root / "scripts/analysis/train_potts_pcd.py"
        eval_script = source_root / "scripts/analysis/eval_potts_pcd.py"
        _require(source_root.is_dir(), f"source root is missing: {source_root}")
        _require(python.is_file(), f"Python executable is missing: {python}")
        _require(train_script.is_file(), f"training script is missing: {train_script}")
        _require(eval_script.is_file(), f"evaluation script is missing: {eval_script}")
        targets = load_target_map(args.target_map, source_root=source_root)
        if not args.execute:
            jobs = build_jobs(targets=targets, raw_output_root=raw_output_root)
            workers = assign_workers(
                jobs,
                gpus=args.gpus,
                slots_per_gpu=int(args.slots_per_gpu),
            )
            _print_plan(
                workers,
                python=python,
                train_script=train_script,
                eval_script=eval_script,
            )
            return 0

        _require(tuple(args.gpus) == (0, 1), "production execution requires --gpus 0 1")
        _require(
            int(args.slots_per_gpu) == 3,
            "production execution requires --slots-per-gpu 3",
        )
        with root_launch_lock(raw_output_root):
            frozen_contract = build_frozen_contract(
                targets=targets,
                source_root=source_root,
                python=python,
                train_script=train_script,
                eval_script=eval_script,
            )
            manifest_path = ensure_run_manifest(raw_output_root, frozen_contract)
            print(f"Frozen run manifest: {manifest_path}")

            jobs = build_jobs(targets=targets, raw_output_root=raw_output_root)
            workers = assign_workers(jobs, gpus=args.gpus, slots_per_gpu=3)
            stop_event = threading.Event()
            registry = ProcessRegistry()
            try:
                with ThreadPoolExecutor(max_workers=len(workers)) as pool:
                    futures = [
                        pool.submit(
                            execute_worker,
                            worker,
                            python=python,
                            train_script=train_script,
                            eval_script=eval_script,
                            source_root=source_root,
                            raw_output_root=raw_output_root,
                            frozen_contract=frozen_contract,
                            registry=registry,
                            stop_event=stop_event,
                        )
                        for worker in workers
                    ]
                    for future in futures:
                        future.result()
            except Exception as exc:
                stop_event.set()
                registry.terminate_all()
                if isinstance(exc, LaunchPlanError):
                    raise
                raise LaunchPlanError(f"production worker failed: {exc}") from exc
            except BaseException:
                stop_event.set()
                registry.terminate_all()
                raise

            assert_frozen_contract_unchanged(frozen_contract)
            outputs = aggregate_all_targets(raw_output_root)
            print("Validated aggregates: " + ", ".join(str(path) for path in outputs))
    except LaunchPlanError as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
