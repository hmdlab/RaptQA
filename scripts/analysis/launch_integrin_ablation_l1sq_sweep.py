#!/usr/bin/env python3
"""Plan or execute the fixed Integrin ablation and L1-squared sweep.

The scientific contract is deliberately narrow: eight conditions, ten training
seeds, the canonical RAPT3 paper configuration, and one final checkpoint at
``<training-root>/<condition>/seed_<seed>/checkpoint_epoch_19999.pth``.

Safety properties
-----------------
* Planning is the default; processes start only with ``--execute``.
* Generated configurations differ from ``rapt3_prod.toml`` only in the training
  seed, logical CUDA device, output directory, PCD flag, freeze-G flag, and
  L1-squared coefficient.
* Every optimizer and scheduler setting is validated before planning or launch.
* A checkpoint is skipped only when its launcher completion record, generated
  config path/size/hash, checkpoint path/size/hash, epoch, and strict model
  state all validate. Every other existing run directory fails closed because
  trajectory-exact resume is unavailable for PCD buffers/RNGs.
* Physical GPUs are isolated with ``CUDA_VISIBLE_DEVICES``; every child sees its
  assigned device as logical ``cuda:0``.
* The immutable manifest freezes every local ``selex_rbm/**/*.py`` source, this
  launcher, data inputs, and relevant runtime/package versions. Sources are
  rechecked before every spawn and after every child completion.
* A root lock, per-job configuration, completion records, event records, and
  combined stdout/stderr logs preserve provenance and prevent duplicate runs.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import functools
import hashlib
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


SEEDS = (123, 456, 789, 1337, 4242, 9001, 10007, 16180339, 27182818, 31415926)
FINAL_CHECKPOINT = "checkpoint_epoch_19999.pth"
MANIFEST_FILENAME = "integrin_ablation_l1sq_manifest.json"
LOCK_FILENAME = ".integrin_ablation_l1sq.lock"
EVENT_LOG_FILENAME = "launcher_events.jsonl"
MANIFEST_SCHEMA_VERSION = 2
JOB_RECORD_SCHEMA_VERSION = 1
CHECKPOINT_EPOCH = 19_999
MODEL_SEQUENCE_LENGTH = 40
MODEL_ALPHABET_SIZE = 4
MODEL_HIDDEN_UNITS_E = 160
MODEL_HIDDEN_UNITS_G = 160
MODEL_NUM_BETAS = 4

RUNTIME_DISTRIBUTIONS = (
    "raptqa",
    "torch",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "logomaker",
    "rapidfuzz",
    "seaborn",
)


@dataclass(frozen=True)
class ConditionSpec:
    """The only training fields that differ between sweep conditions."""

    condition_id: str
    use_pcd: bool
    freeze_g: bool
    l1_square_lambda: float


CONDITIONS = (
    ConditionSpec("reference", True, False, 1.0e-3),
    ConditionSpec("freeze_g", True, True, 1.0e-3),
    ConditionSpec("cd2", False, False, 1.0e-3),
    ConditionSpec("l1sq_0", True, False, 0.0),
    ConditionSpec("l1sq_1e-4", True, False, 1.0e-4),
    ConditionSpec("l1sq_3e-4", True, False, 3.0e-4),
    ConditionSpec("l1sq_3e-3", True, False, 3.0e-3),
    ConditionSpec("l1sq_1e-2", True, False, 1.0e-2),
)
CONDITION_IDS = tuple(condition.condition_id for condition in CONDITIONS)
CONDITION_BY_ID = {condition.condition_id: condition for condition in CONDITIONS}


EXPECTED_RUNTIME: Mapping[str, Any] = {
    "seed": 27182818,
    "resume": False,
    "save_config_copy": True,
}
EXPECTED_DATA: Mapping[str, Any] = {
    "data_dir": "./selex_data/RAPT3/processed/counts",
    "split_file": "./selex_data/RAPT3/metadata/split_info.json",
    "test_fraction": 0.1,
    "split_seed": 1234,
}
EXPECTED_PRETRAIN: Mapping[str, Any] = {
    "enable_E": False,
    "enable_G": False,
    "epochs_E": 0,
    "epochs_G": 0,
    "lr_E": 1.0e-3,
    "lr_G": 1.0e-4,
    "cd_k": 2,
    "top_k": 1_000_000,
    "samples": 1000,
    "hidden_factor_E": 4,
    "hidden_factor_G": 4,
    "light_interval": 1000,
    "heavy_interval": 10000,
}
EXPECTED_MAIN: Mapping[str, Any] = {
    "epochs": 20000,
    "cd_steps": 2,
    "lr_main": 1.0e-4,
    "lr_beta": 1.0e-4,
    "batch_size": 65536,
    "use_pcd": True,
    "l1_square_lambda": 1.0e-3,
    "beta_reg_lambda": 0.0,
    "l1_lambda": 0.0,
    "activation_sparsity_lambda": 0.0,
    "target_active_units": 0,
    "diversity_lambda": 0.0,
    "use_non_negative": True,
    "samples_per_round": 10000,
    "samples_for_distribution": 10000,
    "light_interval": 200,
    "heavy_interval": 200,
    "pct_start": 0.05,
    "div_factor": 8.0,
    "final_div_factor": 100.0,
    "three_phase": False,
    "weight_decay": 0.01,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "cycle_momentum": True,
    "base_momentum": 0.85,
    "max_momentum": 0.95,
    "use_gpu_sampling": True,
    "recycle_buffer_shards": False,
    "recycle_gpu_sampling_caches": False,
}
DEFAULTED_PROTOCOL_FIELDS: Mapping[tuple[str, str], Any] = {
    ("runtime", "device"): None,
    ("runtime", "use_trainer_services"): False,
    ("pretrain", "pseudo_likelihood_chunk_size"): 0,
    ("main", "enable_heavy_logging"): False,
    ("main", "pseudo_likelihood_chunk_size"): 0,
    ("main", "freeze_g"): False,
}


class LaunchPlanError(RuntimeError):
    """Raised before overwriting, resuming, or executing an unsafe run."""


class Action(str, Enum):
    RUN = "run"
    SKIP_COMPLETE = "skip-complete"


@dataclass(frozen=True)
class Job:
    condition: ConditionSpec
    seed: int
    training_root: Path
    run_dir: Path
    config_path: Path
    action: Action

    @property
    def final_checkpoint(self) -> Path:
        return self.run_dir / FINAL_CHECKPOINT

    @property
    def completion_record(self) -> Path:
        return (
            self.training_root
            / "_job_records"
            / self.condition.condition_id
            / f"seed_{self.seed}.json"
        )

    @property
    def label(self) -> str:
        return f"{self.condition.condition_id}/seed_{self.seed}"


@dataclass(frozen=True)
class WorkerPlan:
    worker_id: int
    gpu: int
    jobs: tuple[Job, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LaunchPlanError(message)


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and math.isclose(
            float(actual), expected, rel_tol=0.0, abs_tol=1.0e-15
        )
    return actual == expected


def _section(payload: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = payload.get(name)
    _require(isinstance(value, Mapping), f"base config lacks [{name}] section")
    return value


def _validate_expected_fields(
    section_name: str,
    section: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    for field, expected_value in expected.items():
        _require(field in section, f"base config [{section_name}] lacks explicit {field}")
        actual = section[field]
        _require(
            _same_value(actual, expected_value),
            (
                f"base config [{section_name}].{field} drifted: "
                f"expected {expected_value!r}, observed {actual!r}"
            ),
        )


def validate_base_protocol(payload: Mapping[str, Any]) -> None:
    """Validate the complete paper training protocol before any override."""

    runtime = _section(payload, "runtime")
    data = _section(payload, "data")
    pretrain = _section(payload, "pretrain")
    main = _section(payload, "main")

    _validate_expected_fields("runtime", runtime, EXPECTED_RUNTIME)
    _validate_expected_fields("data", data, EXPECTED_DATA)
    _validate_expected_fields("pretrain", pretrain, EXPECTED_PRETRAIN)
    _validate_expected_fields("main", main, EXPECTED_MAIN)

    for (section_name, field), expected in DEFAULTED_PROTOCOL_FIELDS.items():
        values = _section(payload, section_name)
        actual = values.get(field, expected)
        _require(
            _same_value(actual, expected),
            (
                f"base config [{section_name}].{field} drifted: "
                f"expected {expected!r}, observed {actual!r}"
            ),
        )

    outputs = payload.get("outputs", {})
    _require(isinstance(outputs, Mapping), "base config [outputs] must be a table")
    _require(
        not outputs.get("output_dir"),
        "base config must not pin [outputs].output_dir; the launcher owns it",
    )


def load_and_validate_base_config(path: Path) -> dict[str, Any]:
    """Load both the raw TOML mapping and the package schema, then pin protocol."""

    resolved = Path(path).expanduser().resolve()
    _require(resolved.is_file(), f"missing base config: {resolved}")
    try:
        with resolved.open("rb") as handle:
            payload = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LaunchPlanError(f"cannot parse base config: {resolved}") from exc

    try:
        from selex_rbm.config import load_training_config

        load_training_config(str(resolved))
    except Exception as exc:
        raise LaunchPlanError(f"base config fails the public training schema: {resolved}") from exc

    validate_base_protocol(payload)
    return payload


def _validate_training_root(training_root: Path, source_root: Path) -> Path:
    root = Path(training_root).expanduser().resolve()
    source = Path(source_root).expanduser().resolve()
    home = Path.home().resolve()
    _require(root not in {Path("/"), home, source}, f"unsafe training root: {root}")
    _require(
        not source.is_relative_to(root),
        f"training root is an ancestor of the source repository: {root}",
    )
    _require(not root.is_file(), f"training root is a file: {root}")
    _require(not root.is_symlink(), f"training root must not be a symlink: {root}")
    return root


def classify_run_directory(job: Job) -> Action:
    """Skip only a strictly validated checkpoint bound to its completion record."""

    run_dir = job.run_dir
    if not run_dir.exists():
        _require(
            not job.completion_record.exists(),
            f"completion record exists without its run directory: {job.completion_record}",
        )
        return Action.RUN
    _require(run_dir.is_dir() and not run_dir.is_symlink(), f"unsafe run path: {run_dir}")
    checkpoint = job.final_checkpoint
    if checkpoint.exists():
        _require(checkpoint.is_file(), f"final checkpoint is not a file: {checkpoint}")
        _require(
            not checkpoint.is_symlink(), f"final checkpoint must not be a symlink: {checkpoint}"
        )
        _require(checkpoint.stat().st_size > 0, f"empty final checkpoint: {checkpoint}")
        _require(
            job.completion_record.is_file() and not job.completion_record.is_symlink(),
            (
                "final checkpoint exists without a regular launcher completion record: "
                f"{job.completion_record}"
            ),
        )
        validate_complete_job_record(job)
        return Action.SKIP_COMPLETE
    raise LaunchPlanError(f"incomplete run directory exists and resume is prohibited: {run_dir}")


def _normalize_run_one(run_one: tuple[str, int] | None) -> tuple[str, int] | None:
    if run_one is None:
        return None
    condition_id, seed = run_one
    _require(condition_id in CONDITION_BY_ID, f"unknown condition for --run-one: {condition_id}")
    _require(seed in SEEDS, f"noncanonical seed for --run-one: {seed}")
    return condition_id, seed


def build_jobs(
    *,
    training_root: Path,
    run_one: tuple[str, int] | None = None,
    classify: bool = True,
) -> tuple[Job, ...]:
    """Build the canonical path for every selected condition/seed pair."""

    root = Path(training_root).expanduser().resolve()
    selected = _normalize_run_one(run_one)
    jobs: list[Job] = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            if selected is not None and selected != (condition.condition_id, seed):
                continue
            run_dir = root / condition.condition_id / f"seed_{seed}"
            config_path = root / "_configs" / condition.condition_id / f"seed_{seed}.toml"
            provisional = Job(
                condition=condition,
                seed=seed,
                training_root=root,
                run_dir=run_dir,
                config_path=config_path,
                action=Action.RUN,
            )
            jobs.append(
                Job(
                    condition=condition,
                    seed=seed,
                    training_root=root,
                    run_dir=run_dir,
                    config_path=config_path,
                    action=classify_run_directory(provisional) if classify else Action.RUN,
                )
            )
    _require(bool(jobs), "the launch selection contains no jobs")
    return tuple(jobs)


def build_job_config(base: Mapping[str, Any], job: Job) -> dict[str, Any]:
    """Apply only the six launcher-owned fields to the canonical base mapping."""

    validate_base_protocol(base)
    generated = copy.deepcopy(dict(base))
    runtime = generated.setdefault("runtime", {})
    main = generated.setdefault("main", {})
    outputs = generated.setdefault("outputs", {})

    runtime["seed"] = job.seed
    runtime["device"] = "cuda:0"
    outputs["output_dir"] = str(job.run_dir)
    main["use_pcd"] = job.condition.use_pcd
    main["freeze_g"] = job.condition.freeze_g
    main["l1_square_lambda"] = job.condition.l1_square_lambda

    _require(runtime.get("resume") is False, "generated config unexpectedly enables resume")
    return generated


def _toml_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        _require(math.isfinite(value), f"non-finite TOML float: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_literal(item) for item in value) + "]"
    raise LaunchPlanError(f"unsupported generated TOML value: {value!r}")


def render_training_config(payload: Mapping[str, Any]) -> str:
    """Serialize the flat training tables used by the canonical paper config."""

    lines = [
        "# Generated by launch_integrin_ablation_l1sq_sweep.py.",
        "# Do not edit: an existing nonidentical config is rejected.",
        "",
    ]
    for section_name, section_values in payload.items():
        _require(
            isinstance(section_values, Mapping),
            f"generated [{section_name}] value is not a table",
        )
        lines.append(f"[{section_name}]")
        for key, value in section_values.items():
            _require(
                not isinstance(value, Mapping),
                f"nested generated TOML table is unsupported: {section_name}.{key}",
            )
            lines.append(f"{key} = {_toml_literal(value)}")
        lines.append("")
    rendered = "\n".join(lines)
    try:
        parsed = tomllib.loads(rendered)
    except tomllib.TOMLDecodeError as exc:
        raise LaunchPlanError("internal error: generated config is invalid TOML") from exc
    _require(parsed == payload, "internal error: generated TOML changed the config mapping")
    return rendered


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def materialize_job_config(base: Mapping[str, Any], job: Job) -> Path:
    """Create one immutable config, or verify an identical existing copy."""

    expected = render_training_config(build_job_config(base, job))
    path = job.config_path
    if path.exists():
        _require(path.is_file(), f"generated config path is not a file: {path}")
        observed = path.read_text(encoding="utf-8")
        _require(
            observed == expected,
            f"generated config differs from the frozen protocol: {path}",
        )
        return path

    _atomic_write_text(path, expected)
    try:
        from selex_rbm.config import load_training_config

        loaded = load_training_config(str(path))
    except Exception as exc:
        raise LaunchPlanError(f"generated config fails the public schema: {path}") from exc
    _require(loaded.runtime.resume is False, f"generated config enables resume: {path}")
    _require(loaded.outputs.output_dir == str(job.run_dir), f"generated output path drift: {path}")
    return path


def assign_workers(
    jobs: Sequence[Job],
    *,
    gpus: Sequence[int],
    jobs_per_gpu: int,
) -> tuple[WorkerPlan, ...]:
    """Round-robin runnable jobs across fixed persistent slots on each GPU."""

    gpu_list = tuple(int(gpu) for gpu in gpus)
    _require(bool(gpu_list), "at least one GPU is required")
    _require(len(set(gpu_list)) == len(gpu_list), "GPU indices must be unique")
    _require(all(gpu >= 0 for gpu in gpu_list), "GPU indices must be non-negative")
    _require(jobs_per_gpu > 0, "--jobs-per-gpu must be positive")

    slots = tuple(gpu for gpu in gpu_list for _ in range(jobs_per_gpu))
    buckets: list[list[Job]] = [[] for _ in slots]
    runnable = [job for job in jobs if job.action == Action.RUN]
    for index, job in enumerate(runnable):
        buckets[index % len(slots)].append(job)
    return tuple(
        WorkerPlan(worker_id=index, gpu=gpu, jobs=tuple(buckets[index]))
        for index, gpu in enumerate(slots)
    )


def training_command(job: Job, *, python: Path) -> tuple[str, ...]:
    """Return the shell-free public training command for one generated config."""

    return (
        str(Path(python).expanduser().resolve()),
        "-m",
        "selex_rbm.cli.train",
        "--config",
        str(job.config_path),
        "--device",
        "cuda:0",
    )


def job_environment(
    *,
    gpu: int,
    base_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Isolate one physical GPU and expose it to the child as logical device zero."""

    environment = dict(os.environ if base_environment is None else base_environment)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def discover_runtime_source_files(source_root: Path) -> tuple[Path, ...]:
    """Return every local Python source that can be imported by training."""

    package_root = Path(source_root).expanduser().resolve() / "selex_rbm"
    _require(package_root.is_dir(), f"missing local training package: {package_root}")
    sources = {path.resolve() for path in package_root.rglob("*.py") if path.is_file()}
    sources.add(Path(__file__).resolve())
    _require(bool(sources), f"no local Python training sources found in {package_root}")
    return tuple(sorted(sources, key=str))


@functools.lru_cache(maxsize=None)
def _inspect_python_runtime_cached(python_text: str, source_root_text: str) -> dict[str, Any]:
    python = Path(python_text)
    source_root = Path(source_root_text)
    distribution_names = json.dumps(RUNTIME_DISTRIBUTIONS)
    probe = f"""
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import selex_rbm
import torch

names = {distribution_names}
payload = {{
    "executable": str(Path(sys.executable).resolve()),
    "python_version": sys.version,
    "python_implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "selex_rbm_module": str(Path(selex_rbm.__file__).resolve()),
    "packages": {{name: importlib.metadata.version(name) for name in names}},
    "torch_cuda_build": torch.version.cuda,
    "torch_cudnn_version": torch.backends.cudnn.version(),
}}
print(json.dumps(payload, sort_keys=True))
"""
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            (str(python), "-B", "-c", probe),
            cwd=source_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaunchPlanError(f"cannot inspect training Python runtime: {python}") from exc
    _require(
        completed.returncode == 0,
        (
            f"training Python runtime probe failed ({completed.returncode}): {python}; "
            f"stderr={completed.stderr.strip()!r}"
        ),
    )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise LaunchPlanError(
            f"training Python runtime probe returned invalid JSON: {python}"
        ) from exc
    _require(isinstance(payload, dict), f"invalid training Python runtime metadata: {python}")
    return payload


def inspect_python_runtime(python: Path, source_root: Path) -> dict[str, Any]:
    """Record the exact interpreter, local package import, and dependency builds."""

    executable = Path(python).expanduser().resolve()
    source = Path(source_root).expanduser().resolve()
    payload = copy.deepcopy(_inspect_python_runtime_cached(str(executable), str(source)))
    observed_executable = Path(str(payload.get("executable", ""))).expanduser().resolve()
    _require(
        observed_executable == executable,
        f"runtime probe used {observed_executable}, expected {executable}",
    )
    module_path = Path(str(payload.get("selex_rbm_module", ""))).expanduser().resolve()
    _require(
        module_path.is_relative_to(source / "selex_rbm"),
        f"training Python imports selex_rbm outside source root: {module_path}",
    )
    packages = payload.get("packages")
    _require(
        isinstance(packages, Mapping)
        and set(packages) == set(RUNTIME_DISTRIBUTIONS)
        and all(isinstance(value, str) and value for value in packages.values()),
        f"training Python package-version metadata is incomplete: {python}",
    )
    return payload


def hash_file_records(paths: Sequence[Path]) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for path in sorted((Path(value).expanduser().resolve() for value in paths), key=str):
        _require(path.is_file(), f"cannot freeze missing input: {path}")
        records.append(
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return tuple(records)


def assert_file_records_unchanged(records: Sequence[Mapping[str, Any]]) -> None:
    for record in records:
        path = Path(str(record["path"])).expanduser().resolve()
        _require(path.is_file(), f"frozen input disappeared: {path}")
        _require(
            path.stat().st_size == int(record["size_bytes"])
            and _sha256_file(path) == str(record["sha256"]),
            f"frozen input changed after planning: {path}",
        )


def _regular_file_record(path: Path, *, description: str) -> dict[str, Any]:
    raw_path = Path(path).expanduser()
    _require(raw_path.exists(), f"missing {description}: {raw_path}")
    _require(
        raw_path.is_file() and not raw_path.is_symlink(),
        f"{description} is not a regular file: {raw_path}",
    )
    resolved = raw_path.resolve()
    size_bytes = resolved.stat().st_size
    _require(size_bytes > 0, f"empty {description}: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": size_bytes,
        "sha256": _sha256_file(resolved),
    }


def validate_final_checkpoint(path: Path, *, condition: ConditionSpec) -> dict[str, Any]:
    """Strictly deserialize and load the expected final RAPT3 model checkpoint."""

    checkpoint = Path(path).expanduser().resolve()
    try:
        import torch

        from selex_rbm.models import MultiTemperatureRBM

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise LaunchPlanError(f"cannot strictly load final checkpoint: {checkpoint}") from exc

    _require(isinstance(payload, Mapping), f"checkpoint root is not a mapping: {checkpoint}")
    epoch = payload.get("epoch")
    _require(
        isinstance(epoch, int) and not isinstance(epoch, bool) and epoch == CHECKPOINT_EPOCH,
        f"checkpoint epoch is {epoch!r}, expected {CHECKPOINT_EPOCH}: {checkpoint}",
    )
    state = payload.get("model_state_dict")
    _require(isinstance(state, Mapping), f"checkpoint lacks model_state_dict: {checkpoint}")
    optimizer_state_dict = payload.get("optimizer_state_dict")
    _require(
        isinstance(optimizer_state_dict, Mapping),
        f"checkpoint lacks optimizer_state_dict: {checkpoint}",
    )
    scheduler_state_dict = payload.get("scheduler_state_dict")
    _require(
        isinstance(scheduler_state_dict, Mapping),
        f"checkpoint lacks scheduler_state_dict: {checkpoint}",
    )
    optimizer_state = optimizer_state_dict.get("state")
    _require(
        isinstance(optimizer_state, Mapping) and bool(optimizer_state),
        f"checkpoint optimizer state is empty: {checkpoint}",
    )
    optimizer_steps: list[float] = []
    for parameter_id, parameter_state in optimizer_state.items():
        _require(
            isinstance(parameter_state, Mapping),
            f"checkpoint optimizer state {parameter_id!r} is not a mapping: {checkpoint}",
        )
        raw_step = parameter_state.get("step")
        if isinstance(raw_step, torch.Tensor):
            _require(
                raw_step.numel() == 1 and bool(torch.isfinite(raw_step).all()),
                (
                    f"checkpoint optimizer step for state {parameter_id!r} "
                    f"is not a finite scalar: {checkpoint}"
                ),
            )
            step = float(raw_step.item())
        else:
            _require(
                isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool),
                (
                    f"checkpoint optimizer step for state {parameter_id!r} "
                    f"is not numeric: {checkpoint}"
                ),
            )
            step = float(raw_step)
        _require(
            math.isfinite(step) and step > 0,
            (
                f"checkpoint optimizer step for state {parameter_id!r} "
                f"is not positive: {checkpoint}"
            ),
        )
        optimizer_steps.append(step)
    scheduler_last_epoch = scheduler_state_dict.get("last_epoch")
    _require(
        isinstance(scheduler_last_epoch, int)
        and not isinstance(scheduler_last_epoch, bool)
        and scheduler_last_epoch > 0,
        (
            f"checkpoint scheduler last_epoch is {scheduler_last_epoch!r}, "
            f"expected a positive integer: {checkpoint}"
        ),
    )

    model = MultiTemperatureRBM(
        MODEL_SEQUENCE_LENGTH,
        MODEL_ALPHABET_SIZE,
        MODEL_HIDDEN_UNITS_E,
        MODEL_NUM_BETAS,
        MODEL_HIDDEN_UNITS_G,
        l1_square_lambda=condition.l1_square_lambda,
        beta_reg_lambda=EXPECTED_MAIN["beta_reg_lambda"],
        l1_lambda=EXPECTED_MAIN["l1_lambda"],
        diversity_lambda=EXPECTED_MAIN["diversity_lambda"],
        use_non_negative=EXPECTED_MAIN["use_non_negative"],
    )
    try:
        model.load_state_dict(dict(state), strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise LaunchPlanError(
            f"checkpoint fails strict model-state validation: {checkpoint}"
        ) from exc

    for key, value in state.items():
        _require(
            isinstance(value, torch.Tensor),
            f"checkpoint model state {key!r} is not a tensor: {checkpoint}",
        )
        _require(
            bool(torch.isfinite(value).all()),
            f"checkpoint model state {key!r} contains non-finite values: {checkpoint}",
        )

    if EXPECTED_MAIN["use_non_negative"]:
        for key in ("W", "U"):
            _require(
                bool(torch.all(state[key] >= 0)),
                f"checkpoint model state {key!r} contains negative values: {checkpoint}",
            )

    beta_schedule = model.beta_schedule().detach().cpu()
    _require(
        tuple(beta_schedule.shape) == (MODEL_NUM_BETAS,)
        and bool(torch.isfinite(beta_schedule).all())
        and bool(torch.all(beta_schedule[1:] > beta_schedule[:-1])),
        f"checkpoint beta schedule is invalid: {checkpoint}",
    )
    if condition.freeze_g:
        for key in ("U", "c_v", "b_ht"):
            _require(
                key in state and int(torch.count_nonzero(state[key]).item()) == 0,
                f"freeze_g checkpoint contains non-zero {key}: {checkpoint}",
            )

    return {
        "epoch": epoch,
        "optimizer_step_min": min(optimizer_steps),
        "optimizer_step_max": max(optimizer_steps),
        "scheduler_last_epoch": scheduler_last_epoch,
        "non_negative_weight_tensors_validated": ["W", "U"],
        "model_state_keys": sorted(str(key) for key in state),
        "model_shape": {
            "sequence_length": MODEL_SEQUENCE_LENGTH,
            "alphabet_size": MODEL_ALPHABET_SIZE,
            "hidden_units_e": MODEL_HIDDEN_UNITS_E,
            "hidden_units_g": MODEL_HIDDEN_UNITS_G,
            "num_betas": MODEL_NUM_BETAS,
        },
    }


def _load_completion_record(job: Job) -> Mapping[str, Any]:
    path = job.completion_record
    _require(
        path.is_file() and not path.is_symlink(),
        f"missing regular launcher completion record: {path}",
    )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LaunchPlanError(f"cannot parse launcher completion record: {path}") from exc
    _require(isinstance(payload, Mapping), f"completion record root is not a mapping: {path}")
    return payload


def validate_complete_job_record(job: Job) -> Mapping[str, Any]:
    """Bind one completed job to immutable config and strictly loaded checkpoint."""

    payload = _load_completion_record(job)
    expected_scalars = {
        "schema_version": JOB_RECORD_SCHEMA_VERSION,
        "status": "complete",
        "job": job.label,
        "condition": job.condition.condition_id,
        "seed": job.seed,
        "return_code": 0,
    }
    for field, expected in expected_scalars.items():
        _require(
            payload.get(field) == expected,
            (
                f"completion record {field} is {payload.get(field)!r}, "
                f"expected {expected!r}: {job.completion_record}"
            ),
        )

    config_record = _regular_file_record(job.config_path, description="generated job config")
    archived_config_path = Path(str(payload.get("config_path", ""))).expanduser().resolve()
    _require(
        archived_config_path == Path(config_record["path"]),
        (
            f"completion record config path is {archived_config_path}, "
            f"expected {config_record['path']}: {job.completion_record}"
        ),
    )
    _require(
        payload.get("config_size_bytes") == config_record["size_bytes"],
        f"completion record config size mismatch: {job.completion_record}",
    )
    _require(
        payload.get("config_sha256") == config_record["sha256"],
        f"completion record config SHA-256 mismatch: {job.completion_record}",
    )

    checkpoint_record = _regular_file_record(
        job.final_checkpoint,
        description="final checkpoint",
    )
    archived_checkpoint = payload.get("final_checkpoint")
    _require(
        isinstance(archived_checkpoint, Mapping),
        f"completion record lacks final_checkpoint mapping: {job.completion_record}",
    )
    archived_checkpoint_path = Path(str(archived_checkpoint.get("path", ""))).expanduser().resolve()
    _require(
        archived_checkpoint_path == Path(checkpoint_record["path"]),
        (
            f"completion record checkpoint path is {archived_checkpoint_path}, "
            f"expected {checkpoint_record['path']}: {job.completion_record}"
        ),
    )
    _require(
        archived_checkpoint.get("size_bytes") == checkpoint_record["size_bytes"],
        f"completion record checkpoint size mismatch: {job.completion_record}",
    )
    _require(
        archived_checkpoint.get("sha256") == checkpoint_record["sha256"],
        f"completion record checkpoint SHA-256 mismatch: {job.completion_record}",
    )
    validate_final_checkpoint(job.final_checkpoint, condition=job.condition)

    repeated_checkpoint_record = _regular_file_record(
        job.final_checkpoint,
        description="final checkpoint",
    )
    _require(
        repeated_checkpoint_record == checkpoint_record,
        f"final checkpoint changed while it was being validated: {job.final_checkpoint}",
    )
    return payload


def _resolve_config_input(source_root: Path, configured_path: str) -> Path:
    path = Path(configured_path).expanduser()
    return path.resolve() if path.is_absolute() else (source_root / path).resolve()


def build_frozen_contract(
    *,
    source_root: Path,
    training_root: Path,
    base_config_path: Path,
    base_config: Mapping[str, Any],
    python: Path,
    all_jobs: Sequence[Job],
) -> dict[str, Any]:
    """Freeze code, inputs, exact per-job configs, and the full scientific grid."""

    source = source_root.resolve()
    count_dir = _resolve_config_input(source, str(_section(base_config, "data")["data_dir"]))
    split_file = _resolve_config_input(source, str(_section(base_config, "data")["split_file"]))
    count_files = tuple(sorted(count_dir.glob("*.csv")))
    _require(bool(count_files), f"no canonical RAPT3 count CSVs in {count_dir}")

    runtime_files = discover_runtime_source_files(source)
    runtime_metadata = inspect_python_runtime(python, source)
    job_config_sha256 = {
        job.label: _sha256_text(render_training_config(build_job_config(base_config, job)))
        for job in all_jobs
    }
    return {
        "source_root": str(source),
        "training_root": str(training_root.resolve()),
        "python_runtime": runtime_metadata,
        "base_config": {
            "path": str(base_config_path.resolve()),
            "size_bytes": base_config_path.stat().st_size,
            "sha256": _sha256_file(base_config_path),
        },
        "runtime_sources": list(hash_file_records(runtime_files)),
        "data_inputs": list(hash_file_records((*count_files, split_file))),
        "protocol": {
            "dataset": "RAPT3",
            "conditions": [
                {
                    "condition_id": condition.condition_id,
                    "use_pcd": condition.use_pcd,
                    "freeze_g": condition.freeze_g,
                    "l1_square_lambda": condition.l1_square_lambda,
                }
                for condition in CONDITIONS
            ],
            "seeds": list(SEEDS),
            "epochs": EXPECTED_MAIN["epochs"],
            "final_checkpoint": FINAL_CHECKPOINT,
            "resume": False,
            "logical_device": "cuda:0",
            "base_protocol": copy.deepcopy(dict(base_config)),
            "generated_config_sha256": job_config_sha256,
        },
    }


def assert_frozen_contract_unchanged(contract: Mapping[str, Any]) -> None:
    base = contract["base_config"]
    assert_file_records_unchanged((base,))
    assert_file_records_unchanged(contract["runtime_sources"])
    assert_file_records_unchanged(contract["data_inputs"])


@contextmanager
def root_launch_lock(raw_training_root: Path) -> Iterator[None]:
    """Hold an OS-released exclusive lock for one training root."""

    root = Path(raw_training_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / LOCK_FILENAME
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "owner metadata unavailable"
            raise LaunchPlanError(f"training root is already locked: {root}; {owner}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def ensure_run_manifest(training_root: Path, contract: Mapping[str, Any]) -> Path:
    """Create the immutable root manifest once, or verify exact equality."""

    root = Path(training_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / MANIFEST_FILENAME
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LaunchPlanError(f"cannot parse run manifest: {path}") from exc
        _require(
            payload.get("schema_version") == MANIFEST_SCHEMA_VERSION,
            f"manifest schema mismatch: {path}",
        )
        _require(
            payload.get("contract") == contract,
            f"manifest contract differs from the current protocol: {path}",
        )
        return path

    unexplained = [
        child for child in root.iterdir() if child.name not in {LOCK_FILENAME, MANIFEST_FILENAME}
    ]
    _require(
        not unexplained,
        f"training root has artifacts but no manifest: {root}",
    )
    _atomic_write_json(
        path,
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "created_by": {"pid": os.getpid(), "hostname": socket.gethostname()},
            "contract": contract,
        },
    )
    return path


def verify_existing_manifest_for_plan(training_root: Path, contract: Mapping[str, Any]) -> None:
    """Read-only manifest validation used by plan-only mode."""

    root = Path(training_root).expanduser().resolve()
    if not root.exists():
        return
    _require(root.is_dir(), f"training root is not a directory: {root}")
    path = root / MANIFEST_FILENAME
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LaunchPlanError(f"cannot parse run manifest: {path}") from exc
        _require(
            payload.get("schema_version") == MANIFEST_SCHEMA_VERSION,
            f"manifest schema mismatch: {path}",
        )
        _require(
            payload.get("contract") == contract,
            f"manifest contract differs from the current protocol: {path}",
        )
        return
    unexplained = [child for child in root.iterdir() if child.name != LOCK_FILENAME]
    _require(
        not unexplained,
        f"training root has artifacts but no manifest: {root}",
    )


def prepare_shared_dataset_cache(
    source_root: Path, base_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Build/validate the ignored dataset cache once before parallel children."""

    data_dir = _resolve_config_input(source_root, str(_section(base_config, "data")["data_dir"]))
    try:
        from selex_rbm.data import RnaSeqBetaDataset

        dataset = RnaSeqBetaDataset(str(data_dir))
        _require(
            (dataset.D, dataset.Q, dataset.num_betas) == (40, 4, 4),
            "prewarmed RAPT3 dataset violates the 40-nt/four-round contract",
        )
    except Exception as exc:
        raise LaunchPlanError(f"failed to prewarm the shared RAPT3 cache: {data_dir}") from exc
    cache = data_dir / ".rna_seq_beta_cache_v1.pt"
    _require(
        cache.is_file() and cache.stat().st_size > 0, f"dataset cache was not created: {cache}"
    )
    return {
        "path": str(cache),
        "size_bytes": cache.stat().st_size,
        "sha256": _sha256_file(cache),
    }


class ProcessRegistry:
    """Track children so the first worker failure terminates active peers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[Any]] = set()
        self._stopping = False

    def register(self, process: subprocess.Popen[Any]) -> None:
        with self._lock:
            if not self._stopping:
                self._processes.add(process)
                return
        process.terminate()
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
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class EventLogger:
    """Append complete JSON records without interleaving worker writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_cache_unchanged(cache_record: Mapping[str, Any]) -> None:
    assert_file_records_unchanged((cache_record,))


def run_job(
    job: Job,
    *,
    gpu: int,
    worker_id: int,
    source_root: Path,
    python: Path,
    contract: Mapping[str, Any],
    cache_record: Mapping[str, Any],
    registry: ProcessRegistry,
    events: EventLogger,
) -> None:
    """Run one fresh 20k-epoch child and require its exact final checkpoint."""

    _require(job.action == Action.RUN, f"worker received non-runnable job: {job.label}")
    assert_frozen_contract_unchanged(contract)
    _assert_cache_unchanged(cache_record)
    _require(
        classify_run_directory(job) == Action.RUN,
        f"job state changed after planning: {job.label}",
    )
    _require(job.config_path.is_file(), f"job config was not materialized: {job.config_path}")

    command = training_command(job, python=python)
    environment = job_environment(gpu=gpu)
    log_path = job.training_root / "_logs" / job.condition.condition_id / f"seed_{job.seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = _utc_now()
    events.append(
        {
            "event": "job_started",
            "at_utc": started,
            "job": job.label,
            "worker_id": worker_id,
            "physical_gpu": gpu,
            "logical_device": "cuda:0",
            "command": list(command),
            "log_path": str(log_path),
        }
    )

    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"started_at_utc={started}\n")
        handle.write(f"worker_id={worker_id}\n")
        handle.write(f"physical_gpu={gpu}\n")
        handle.write("CUDA_VISIBLE_DEVICES=" + environment["CUDA_VISIBLE_DEVICES"] + "\n")
        handle.write("command=" + shlex.join(command) + "\n")
        handle.flush()
        assert_frozen_contract_unchanged(contract)
        _assert_cache_unchanged(cache_record)
        process = subprocess.Popen(
            command,
            cwd=source_root,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        registry.register(process)
        try:
            return_code = process.wait()
        finally:
            registry.unregister(process)

    finished = _utc_now()
    assert_frozen_contract_unchanged(contract)
    _assert_cache_unchanged(cache_record)
    if return_code != 0:
        events.append(
            {
                "event": "job_failed",
                "at_utc": finished,
                "job": job.label,
                "worker_id": worker_id,
                "physical_gpu": gpu,
                "return_code": return_code,
                "log_path": str(log_path),
            }
        )
        raise LaunchPlanError(
            f"training failed for {job.label} with return code {return_code}; log={log_path}"
        )

    config_record = _regular_file_record(
        job.config_path,
        description="generated job config",
    )
    checkpoint_record = _regular_file_record(
        job.final_checkpoint,
        description="final checkpoint",
    )
    checkpoint_validation = validate_final_checkpoint(
        job.final_checkpoint,
        condition=job.condition,
    )
    repeated_checkpoint_record = _regular_file_record(
        job.final_checkpoint,
        description="final checkpoint",
    )
    _require(
        repeated_checkpoint_record == checkpoint_record,
        f"final checkpoint changed while it was being validated: {job.final_checkpoint}",
    )
    assert_frozen_contract_unchanged(contract)
    _assert_cache_unchanged(cache_record)
    record = {
        "schema_version": JOB_RECORD_SCHEMA_VERSION,
        "status": "complete",
        "job": job.label,
        "condition": job.condition.condition_id,
        "seed": job.seed,
        "worker_id": worker_id,
        "physical_gpu": gpu,
        "logical_device": "cuda:0",
        "started_at_utc": started,
        "finished_at_utc": finished,
        "return_code": return_code,
        "command": list(command),
        "config_path": config_record["path"],
        "config_size_bytes": config_record["size_bytes"],
        "config_sha256": config_record["sha256"],
        "log_path": str(log_path),
        "final_checkpoint": checkpoint_record,
        "checkpoint_validation": checkpoint_validation,
        "dataset_cache": dict(cache_record),
    }
    _atomic_write_json(job.completion_record, record)
    validate_complete_job_record(job)
    events.append(
        {
            "event": "job_completed",
            "at_utc": finished,
            "job": job.label,
            "worker_id": worker_id,
            "physical_gpu": gpu,
            "checkpoint_sha256": record["final_checkpoint"]["sha256"],
        }
    )


def execute_worker(
    worker: WorkerPlan,
    *,
    source_root: Path,
    python: Path,
    contract: Mapping[str, Any],
    cache_record: Mapping[str, Any],
    registry: ProcessRegistry,
    events: EventLogger,
) -> None:
    for job in worker.jobs:
        run_job(
            job,
            gpu=worker.gpu,
            worker_id=worker.worker_id,
            source_root=source_root,
            python=python,
            contract=contract,
            cache_record=cache_record,
            registry=registry,
            events=events,
        )


def execute_workers(
    workers: Sequence[WorkerPlan],
    *,
    source_root: Path,
    python: Path,
    contract: Mapping[str, Any],
    cache_record: Mapping[str, Any],
    training_root: Path,
) -> None:
    active = tuple(worker for worker in workers if worker.jobs)
    if not active:
        return
    registry = ProcessRegistry()
    events = EventLogger(training_root / EVENT_LOG_FILENAME)
    with ThreadPoolExecutor(max_workers=len(active)) as executor:
        futures = [
            executor.submit(
                execute_worker,
                worker,
                source_root=source_root,
                python=python,
                contract=contract,
                cache_record=cache_record,
                registry=registry,
                events=events,
            )
            for worker in active
        ]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            registry.terminate_all()
            for future in futures:
                future.cancel()
            raise


def print_plan(
    jobs: Sequence[Job],
    workers: Sequence[WorkerPlan],
    *,
    python: Path,
    execute: bool,
) -> None:
    runnable = sum(job.action == Action.RUN for job in jobs)
    complete = sum(job.action == Action.SKIP_COMPLETE for job in jobs)
    mode = "EXECUTE" if execute else "PLAN-ONLY"
    active_workers = sum(bool(worker.jobs) for worker in workers)
    print(
        f"{mode}: selected={len(jobs)}, run={runnable}, "
        f"skip-complete={complete}, active-workers={active_workers}"
    )
    assignment = {job.label: worker.gpu for worker in workers for job in worker.jobs}
    for job in jobs:
        if job.action == Action.SKIP_COMPLETE:
            print(f"  [skip-complete] {job.label} -> {job.final_checkpoint}")
            continue
        gpu = assignment[job.label]
        command = shlex.join(training_command(job, python=python))
        print(f"  [run] {job.label}")
        print(f"    CUDA_VISIBLE_DEVICES={gpu} {command}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--base-config", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--jobs-per-gpu", type=int, default=3)
    parser.add_argument(
        "--run-one",
        nargs=2,
        metavar=("CONDITION", "SEED"),
        help="Select one canonical condition/seed pair; still requires --execute to run.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate and print the plan without creating files (the default).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Create the frozen manifest/configs and launch training children.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    source_root = args.source_root.expanduser().resolve()
    _require(source_root.is_dir(), f"missing source root: {source_root}")
    training_root = _validate_training_root(args.training_root, source_root)
    python = args.python.expanduser().resolve()
    _require(python.is_file(), f"missing Python executable: {python}")
    base_config_path = (
        args.base_config.expanduser().resolve()
        if args.base_config is not None
        else source_root / "config/reference/rapt3_prod.toml"
    )
    base = load_and_validate_base_config(base_config_path)

    run_one: tuple[str, int] | None = None
    if args.run_one is not None:
        condition_id, raw_seed = args.run_one
        try:
            seed = int(raw_seed)
        except ValueError as exc:
            raise LaunchPlanError(f"invalid --run-one seed: {raw_seed}") from exc
        run_one = _normalize_run_one((condition_id, seed))

    all_jobs = build_jobs(training_root=training_root, classify=False)
    selected_jobs = build_jobs(training_root=training_root, run_one=run_one)
    contract = build_frozen_contract(
        source_root=source_root,
        training_root=training_root,
        base_config_path=base_config_path,
        base_config=base,
        python=python,
        all_jobs=all_jobs,
    )
    workers = assign_workers(
        selected_jobs,
        gpus=args.gpus,
        jobs_per_gpu=args.jobs_per_gpu,
    )
    print_plan(selected_jobs, workers, python=python, execute=args.execute)

    if not args.execute:
        verify_existing_manifest_for_plan(training_root, contract)
        return 0

    with root_launch_lock(training_root):
        selected_jobs = build_jobs(training_root=training_root, run_one=run_one)
        workers = assign_workers(
            selected_jobs,
            gpus=args.gpus,
            jobs_per_gpu=args.jobs_per_gpu,
        )
        ensure_run_manifest(training_root, contract)
        assert_frozen_contract_unchanged(contract)
        cache_record = prepare_shared_dataset_cache(source_root, base)
        for job in selected_jobs:
            if job.action == Action.RUN:
                materialize_job_config(base, job)
        execute_workers(
            workers,
            source_root=source_root,
            python=python,
            contract=contract,
            cache_record=cache_record,
            training_root=training_root,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LaunchPlanError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
