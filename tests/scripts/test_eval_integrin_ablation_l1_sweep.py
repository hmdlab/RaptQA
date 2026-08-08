from __future__ import annotations

import bz2
import copy
import importlib.util
import json
import math
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from selex_rbm.models import MultiTemperatureRBM


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "config/reference/rapt3_prod.toml"
SCRIPT_PATH = REPO_ROOT / "scripts" / "analysis" / "eval_integrin_ablation_l1_sweep.py"
SPEC = importlib.util.spec_from_file_location("eval_integrin_ablation_l1_sweep", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)
launcher = evaluator.launcher


def _write_config(
    path: Path,
    *,
    seed: int,
    use_pcd: bool,
    freeze_g: bool,
    l1_square_lambda: float,
    run_dir: Path | None = None,
    generated_config_path: Path | None = None,
) -> None:
    payload = copy.deepcopy(launcher.load_and_validate_base_config(BASE_CONFIG))
    runtime = payload["runtime"]
    pretrain = payload["pretrain"]
    main = payload["main"]
    runtime["seed"] = seed
    runtime["device"] = "cuda:0"
    runtime["use_trainer_services"] = False
    if generated_config_path is not None:
        runtime["config_path"] = str(generated_config_path.resolve())
    pretrain["pseudo_likelihood_chunk_size"] = 0
    main["use_pcd"] = use_pcd
    main["freeze_g"] = freeze_g
    main["l1_square_lambda"] = l1_square_lambda
    main["enable_heavy_logging"] = False
    main["pseudo_likelihood_chunk_size"] = 0
    payload["outputs"] = {"output_dir": str((run_dir or path.parent).resolve())}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(launcher.render_training_config(payload), encoding="utf-8")


def _write_checkpoint(
    path: Path,
    *,
    epoch: int = evaluator.CHECKPOINT_EPOCH,
    checkpoint_case: str | None = None,
) -> None:
    model = MultiTemperatureRBM(
        evaluator.SEQUENCE_LENGTH,
        evaluator.ALPHABET_SIZE,
        evaluator.HIDDEN_UNITS_E,
        evaluator.NUM_BETAS,
        evaluator.HIDDEN_UNITS_G,
    )
    with torch.no_grad():
        model.W.clamp_(min=0)
        model.U.clamp_(min=0)
        if checkpoint_case == "negative_w":
            model.W.reshape(-1)[0] = -0.1
        elif checkpoint_case == "negative_u":
            model.U.reshape(-1)[0] = -0.1
    optimizer_state: dict[str, object] = {
        "state": {0: {"step": torch.tensor(1.0)}},
        "param_groups": [{"params": [0]}],
    }
    scheduler_state: dict[str, object] = {"last_epoch": 1}
    if checkpoint_case == "empty_optimizer":
        optimizer_state["state"] = {}
    elif checkpoint_case == "zero_optimizer_step":
        optimizer_state["state"] = {0: {"step": torch.tensor(0.0)}}
    elif checkpoint_case == "scheduler_not_advanced":
        scheduler_state["last_epoch"] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer_state,
            "scheduler_state_dict": scheduler_state,
        },
        path,
    )


def _materialize_launcher_fixture(
    training_root: Path,
    *,
    condition: str = "reference",
    seed: int = 123,
) -> tuple[Path, Path]:
    root = training_root.resolve()
    base = launcher.load_and_validate_base_config(BASE_CONFIG)
    all_jobs = launcher.build_jobs(training_root=root, classify=False)
    contract = launcher.build_frozen_contract(
        source_root=REPO_ROOT,
        training_root=root,
        base_config_path=BASE_CONFIG,
        base_config=base,
        python=Path(sys.executable),
        all_jobs=all_jobs,
    )
    launcher.ensure_run_manifest(root, contract)
    job = launcher.build_jobs(
        training_root=root,
        run_one=(condition, seed),
        classify=False,
    )[0]
    launcher.materialize_job_config(base, job)
    _write_config(
        job.run_dir / "config_resolved.toml",
        seed=seed,
        use_pcd=job.condition.use_pcd,
        freeze_g=job.condition.freeze_g,
        l1_square_lambda=job.condition.l1_square_lambda,
        run_dir=job.run_dir,
        generated_config_path=job.config_path,
    )
    _write_checkpoint(job.final_checkpoint)
    record_path = root / "_job_records" / condition / f"seed_{seed}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(
            {
                "schema_version": launcher.JOB_RECORD_SCHEMA_VERSION,
                "status": "complete",
                "job": job.label,
                "condition": condition,
                "seed": seed,
                "return_code": 0,
                "config_path": str(job.config_path),
                "config_size_bytes": job.config_path.stat().st_size,
                "config_sha256": evaluator.sha256_file(job.config_path),
                "final_checkpoint": {
                    "path": str(job.final_checkpoint),
                    "size_bytes": job.final_checkpoint.stat().st_size,
                    "sha256": evaluator.sha256_file(job.final_checkpoint),
                },
            }
        ),
        encoding="utf-8",
    )
    return job.run_dir, job.final_checkpoint


def _write_fastq(path: Path, sequences: list[str]) -> None:
    with bz2.open(path, "wt") as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f"@read{index}\n{sequence}\n+\n{'I' * len(sequence)}\n")


def test_condition_contract_is_exactly_the_paper_sweep() -> None:
    observed = {
        condition: (
            spec.use_pcd,
            spec.freeze_g,
            spec.l1_square_lambda,
        )
        for condition, spec in evaluator.CONDITION_SPECS.items()
    }

    assert observed == {
        "reference": (True, False, 1e-3),
        "freeze_g": (True, True, 1e-3),
        "cd2": (False, False, 1e-3),
        "l1sq_0": (True, False, 0.0),
        "l1sq_1e-4": (True, False, 1e-4),
        "l1sq_3e-4": (True, False, 3e-4),
        "l1sq_3e-3": (True, False, 3e-3),
        "l1sq_1e-2": (True, False, 1e-2),
    }
    assert evaluator.PAPER_SEEDS == (
        27182818,
        31415926,
        16180339,
        123,
        456,
        789,
        1337,
        4242,
        9001,
        10007,
    )


def test_run_validation_binds_deterministic_path_config_and_checkpoint_hash(
    tmp_path: Path,
) -> None:
    run_dir, checkpoint = _materialize_launcher_fixture(tmp_path)

    artifact = evaluator.validate_run_artifact(tmp_path, "reference", 123)

    assert artifact.run_dir == run_dir.resolve()
    assert artifact.checkpoint.path == checkpoint.resolve()
    assert artifact.checkpoint.sha256 == evaluator.sha256_file(checkpoint)
    assert artifact.config.path == (run_dir / "config_resolved.toml").resolve()
    assert (
        artifact.generated_config.path == (tmp_path / "_configs/reference/seed_123.toml").resolve()
    )
    assert (
        artifact.launcher_job_record.path
        == (tmp_path / "_job_records/reference/seed_123.json").resolve()
    )
    assert artifact.launcher_manifest.path == (tmp_path / launcher.MANIFEST_FILENAME).resolve()
    assert artifact.checkpoint_epoch == 19999
    assert artifact.model_shape == {
        "sequence_length": 40,
        "alphabet_size": 4,
        "hidden_units_e": 160,
        "hidden_units_g": 160,
        "num_betas": 4,
    }
    launcher_inputs = evaluator._validate_data_inputs_against_launcher_manifest(
        launcher_manifest=evaluator._launcher_manifest_summary([artifact]),
        global_inputs={
            "split_json": evaluator.file_record(
                REPO_ROOT / "selex_data/RAPT3/metadata/split_info.json"
            ).as_dict(),
            "training_count_csvs": [
                evaluator.file_record(path).as_dict()
                for path in sorted((REPO_ROOT / "selex_data/RAPT3/processed/counts").glob("*.csv"))
            ],
        },
        partial_only=False,
    )
    assert len(launcher_inputs) == 5


@pytest.mark.parametrize(
    ("checkpoint_case", "match"),
    [
        ("empty_optimizer", "optimizer state is empty"),
        ("zero_optimizer_step", "optimizer step"),
        ("scheduler_not_advanced", "scheduler last_epoch"),
        ("negative_w", "tensor W contains negative values"),
        ("negative_u", "tensor U contains negative values"),
    ],
)
def test_model_state_rejects_missing_training_progress(
    tmp_path: Path,
    checkpoint_case: str,
    match: str,
) -> None:
    checkpoint = tmp_path / "checkpoint_epoch_19999.pth"
    _write_checkpoint(checkpoint, checkpoint_case=checkpoint_case)
    resolved_config = launcher.load_and_validate_base_config(BASE_CONFIG)

    with pytest.raises(ValueError, match=match):
        evaluator._validate_model_state(
            checkpoint,
            resolved_config=resolved_config,
            condition=evaluator.CONDITION_SPECS["reference"],
        )


@pytest.mark.parametrize(
    ("condition", "seed", "use_pcd", "freeze_g", "l1_square_lambda", "match"),
    [
        ("reference", 456, False, False, 1e-3, "main.use_pcd"),
        ("reference", 456, True, True, 1e-3, "main.freeze_g"),
        ("reference", 456, True, False, 3e-4, "main.l1_square_lambda"),
        ("reference", 123, True, False, 1e-3, "runtime.seed"),
    ],
)
def test_run_validation_rejects_config_drift(
    tmp_path: Path,
    condition: str,
    seed: int,
    use_pcd: bool,
    freeze_g: bool,
    l1_square_lambda: float,
    match: str,
) -> None:
    run_dir = tmp_path / condition / f"seed_{seed}"
    generated_config = tmp_path / "_configs" / condition / f"seed_{seed}.toml"
    config_seed = 999 if match == "runtime.seed" else seed
    config_path = run_dir / "config_resolved.toml"
    _write_config(
        config_path,
        seed=config_seed,
        use_pcd=use_pcd,
        freeze_g=freeze_g,
        l1_square_lambda=l1_square_lambda,
        run_dir=run_dir,
        generated_config_path=generated_config,
    )
    payload = evaluator._load_resolved_config(config_path)

    with pytest.raises(ValueError, match=match):
        evaluator._validate_config(
            payload,
            path=config_path,
            condition=evaluator.CONDITION_SPECS[condition],
            seed=seed,
            run_dir=run_dir.resolve(),
            generated_config_path=generated_config.resolve(),
            require_resolved_defaults=True,
        )


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("runtime", "resume", True),
        ("data", "split_seed", 999),
        ("pretrain", "cd_k", 1),
        ("main", "weight_decay", 0.02),
        ("main", "pct_start", 0.1),
        ("main", "adam_beta1", 0.8),
    ],
)
def test_resolved_config_rejects_fixed_protocol_drift(
    tmp_path: Path,
    section: str,
    field: str,
    bad_value: object,
) -> None:
    run_dir = (tmp_path / "reference/seed_123").resolve()
    generated_config = (tmp_path / "_configs/reference/seed_123.toml").resolve()
    config_path = run_dir / "config_resolved.toml"
    _write_config(
        config_path,
        seed=123,
        use_pcd=True,
        freeze_g=False,
        l1_square_lambda=1e-3,
        run_dir=run_dir,
        generated_config_path=generated_config,
    )
    payload = evaluator._load_resolved_config(config_path)
    payload[section][field] = bad_value

    with pytest.raises(ValueError, match=rf"{section}\.{field}"):
        evaluator._validate_config(
            payload,
            path=config_path,
            condition=evaluator.CONDITION_SPECS["reference"],
            seed=123,
            run_dir=run_dir,
            generated_config_path=generated_config,
            require_resolved_defaults=True,
        )


def test_resolved_config_compares_normalized_data_paths_semantically(
    tmp_path: Path,
) -> None:
    run_dir = (tmp_path / "reference/seed_123").resolve()
    generated_config = (tmp_path / "_configs/reference/seed_123.toml").resolve()
    config_path = run_dir / "config_resolved.toml"
    _write_config(
        config_path,
        seed=123,
        use_pcd=True,
        freeze_g=False,
        l1_square_lambda=1e-3,
        run_dir=run_dir,
        generated_config_path=generated_config,
    )
    payload = evaluator._load_resolved_config(config_path)
    payload["data"]["data_dir"] = "selex_data/RAPT3/processed/counts"
    payload["data"]["split_file"] = "selex_data/RAPT3/metadata/split_info.json"

    evaluator._validate_config(
        payload,
        path=config_path,
        condition=evaluator.CONDITION_SPECS["reference"],
        seed=123,
        run_dir=run_dir,
        generated_config_path=generated_config,
        require_resolved_defaults=True,
    )


def test_launcher_archive_rejects_job_or_full_grid_hash_drift(tmp_path: Path) -> None:
    _materialize_launcher_fixture(tmp_path)
    job_record_path = tmp_path / "_job_records/reference/seed_123.json"
    original_job_record = json.loads(job_record_path.read_text(encoding="utf-8"))
    tampered_job_record = copy.deepcopy(original_job_record)
    tampered_job_record["final_checkpoint"]["sha256"] = "0" * 64
    job_record_path.write_text(json.dumps(tampered_job_record), encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        evaluator.validate_run_artifact(tmp_path, "reference", 123)

    job_record_path.write_text(json.dumps(original_job_record), encoding="utf-8")
    manifest_path = tmp_path / launcher.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["contract"]["protocol"]["generated_config_sha256"]["cd2/seed_456"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="deterministically rendered 8 x 10 grid"):
        evaluator.validate_run_artifact(tmp_path, "reference", 123)


def test_launcher_archive_rejects_runtime_source_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_launcher_fixture(tmp_path)
    manifest_path = tmp_path / launcher.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archived_source = Path(manifest["contract"]["runtime_sources"][0]["path"]).resolve()
    real_sha256 = evaluator.sha256_file

    def drifted_sha256(path: Path) -> str:
        if Path(path).resolve() == archived_source:
            return "0" * 64
        return real_sha256(path)

    monkeypatch.setattr(evaluator, "sha256_file", drifted_sha256)

    with pytest.raises(ValueError, match="runtime source .* SHA-256"):
        evaluator.validate_run_artifact(tmp_path, "reference", 123)


def test_36nt_substring_extraction_accepts_arbitrary_upstream_bases(
    tmp_path: Path,
) -> None:
    forward = evaluator.FORWARD_EXTRACTION_ANCHOR_DNA
    reverse = evaluator.REVERSE_ANCHOR_DNA
    previous = tmp_path / "previous.fastq.bz2"
    final = tmp_path / "final.fastq.bz2"
    _write_fastq(
        previous,
        ["CG" + forward + "AAAA" + reverse] * 5
        + [forward + "CCCC" + reverse] * 6
        + ["T" + forward + "GGGGG" + reverse],
    )
    _write_fastq(
        final,
        ["A" + forward + "AAAA" + reverse] * 7
        + ["TT" + forward + "CCCC" + reverse] * 8
        + [forward + "GGGGG" + reverse],
    )
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps({"train_seqs": [], "test_seqs": ["AAAA", "CCCC"]}),
        encoding="utf-8",
    )

    frame, metadata = evaluator.build_partial_cohort(
        previous_fastq=previous,
        final_fastq=final,
        split_json=split,
        sequence_length=4,
        read_count_threshold=5,
        expected_n=2,
        expected_round_stats=None,
    )

    assert frame["sequence"].tolist() == ["AAAA", "CCCC"]
    assert metadata["n_selected"] == 2
    assert metadata["forward_extraction_anchor_dna"] == forward
    assert metadata["previous_fastq_filtering"]["filtered_fixed_length_reads"] == 11
    assert metadata["final_fastq_filtering"]["filtered_fixed_length_reads"] == 15


def test_partial_pearson_uses_n_minus_three_degrees_of_freedom() -> None:
    x = np.asarray([1.0, 3.0, 2.0, 7.0, 6.0, 9.0])
    y = np.asarray([2.0, 1.0, 4.0, 3.0, 8.0, 7.0])
    z = np.asarray([0.1, 0.2, 0.2, 0.5, 0.7, 0.9])

    observed = evaluator.partial_pearson(x, y, z)

    assert observed.n == 6
    assert observed.degrees_of_freedom == 3
    assert -1.0 <= observed.r <= 1.0
    assert 0.0 <= observed.p_value <= 1.0


def test_condition_aggregation_uses_sample_sd_and_nominal_p_counts() -> None:
    rows = [
        {
            "condition": "reference",
            "seed": 123,
            "partial_r": -0.4,
            "partial_p": 0.01,
            "partial_n": 61,
            "nll_mean_nats_per_nt": 1.0,
            "nll_n": 69,
        },
        {
            "condition": "reference",
            "seed": 456,
            "partial_r": -0.6,
            "partial_p": 0.2,
            "partial_n": 61,
            "nll_mean_nats_per_nt": 3.0,
            "nll_n": 69,
        },
    ]

    aggregate = evaluator.aggregate_seed_rows(rows)[0]

    assert aggregate["condition"] == "reference"
    assert aggregate["n_seeds"] == 2
    assert aggregate["partial_r_mean"] == pytest.approx(-0.5)
    assert aggregate["partial_r_sd_sample_ddof1"] == pytest.approx(math.sqrt(0.02))
    assert aggregate["partial_nominal_p_lt_0_05_seed_count"] == 1
    assert aggregate["partial_nominal_p_ge_0_05_seed_count"] == 1
    assert aggregate["nll_mean_nats_per_nt"] == pytest.approx(2.0)
    assert aggregate["nll_sd_sample_ddof1"] == pytest.approx(math.sqrt(2.0))


def test_nll_evaluation_uses_exact_ais_protocol_and_length_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_ais(**kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(kwargs)
        return torch.tensor([-40.0, -80.0]), torch.tensor(4.0)

    monkeypatch.setattr(
        evaluator,
        "compute_ais_log_likelihood_temperature_annealing",
        fake_ais,
    )
    artifact = SimpleNamespace(
        condition="reference",
        seed=123,
        checkpoint=SimpleNamespace(sha256="a" * 64),
    )
    model = MultiTemperatureRBM(40, 4, 160, 4, 160)
    visible = torch.zeros((2, 160), dtype=torch.float32)
    beta = torch.tensor([3, 3], dtype=torch.long)
    records = [
        {
            "dataset_index": 1,
            "sequence_id": 10,
            "sequence": "A" * 40,
            "final_round_read_count": 5.0,
            "beta_index": 3,
        },
        {
            "dataset_index": 2,
            "sequence_id": 11,
            "sequence": "C" * 40,
            "final_round_read_count": 7.0,
            "beta_index": 3,
        },
    ]

    metrics, rows = evaluator.evaluate_nll(
        artifact=artifact,
        model=model,
        visible_batch=visible,
        beta_batch=beta,
        cohort_records=records,
        device=torch.device("cpu"),
    )

    assert len(calls) == 1
    assert calls[0]["num_ais_chains"] == 128
    assert calls[0]["K_intermediate_betas_ais"] == 1000
    assert calls[0]["S_gibbs_steps_ais"] == 2
    assert calls[0]["ais_beta_exponent_alpha"] == 4.0
    assert metrics["nll_n"] == 2
    assert metrics["nll_mean_nats_per_nt"] == pytest.approx(1.5)
    assert metrics["ais_sem_log_z"] == pytest.approx(4.0)
    assert metrics["ais_sem_nll_per_nt"] == pytest.approx(0.1)
    assert [row["nll_nats_per_nt"] for row in rows] == pytest.approx([1.0, 2.0])


def _materialize_resumable_result(
    tmp_path: Path,
    *,
    include_nll: bool,
) -> tuple[Path, dict[str, object], Path]:
    run_dir = tmp_path / "runs" / "reference" / "seed_123"
    run_dir.mkdir(parents=True)
    partial_csv = run_dir / "partial_correlation_per_sequence.csv"
    partial_rows = [
        {
            "design_score_e_zero_temperature": score,
            "log10_enrichment": response,
            "gc_fraction": gc,
        }
        for score, response, gc in zip(
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
            [0.2, 1.4, 0.7, 2.2, 1.8, 3.1],
            [0.1, 0.3, 0.2, 0.7, 0.4, 0.8],
            strict=True,
        )
    ]
    evaluator._atomic_write_csv(
        partial_csv,
        partial_rows,
        fieldnames=(
            "design_score_e_zero_temperature",
            "log10_enrichment",
            "gc_fraction",
        ),
    )
    scores = np.asarray(
        [row["design_score_e_zero_temperature"] for row in partial_rows],
        dtype=np.float64,
    )
    response = np.asarray(
        [row["log10_enrichment"] for row in partial_rows],
        dtype=np.float64,
    )
    gc_fraction = np.asarray(
        [row["gc_fraction"] for row in partial_rows],
        dtype=np.float64,
    )
    raw = evaluator.pearsonr(scores, response)
    adjusted = evaluator.partial_pearson(scores, response, gc_fraction)
    metrics: dict[str, object] = {
        "partial_n": adjusted.n,
        "partial_test_degrees_of_freedom": adjusted.degrees_of_freedom,
        "raw_pearson_r": float(raw.statistic),
        "raw_pearson_p": float(raw.pvalue),
        "partial_r": adjusted.r,
        "partial_p": adjusted.p_value,
        "nll_n": None,
        "nll_mean_nats_per_nt": None,
        "nll_per_sequence_sd_sample_ddof1": None,
        "ais_sem_log_z": None,
        "ais_sem_nll_per_nt": None,
    }
    output_paths = {"partial_correlation_per_sequence_csv": partial_csv}
    if include_nll:
        nll_csv = run_dir / "nll_per_sequence.csv"
        nll_values = np.asarray([0.75, 1.25, 2.5, 3.0], dtype=np.float64)
        evaluator._atomic_write_csv(
            nll_csv,
            [{"nll_nats_per_nt": float(value)} for value in nll_values],
            fieldnames=("nll_nats_per_nt",),
        )
        output_paths["nll_per_sequence_csv"] = nll_csv
        metrics.update(
            {
                "nll_n": len(nll_values),
                "nll_mean_nats_per_nt": float(nll_values.mean()),
                "nll_per_sequence_sd_sample_ddof1": float(nll_values.std(ddof=1)),
                "ais_sem_log_z": 0.4,
                "ais_sem_nll_per_nt": 0.01,
            }
        )
    contract = {"condition": "reference", "seed": 123, "checkpoint_sha256": "a" * 64}
    evaluator.write_run_result(
        run_dir=run_dir,
        contract=contract,
        metrics=metrics,
        output_paths=output_paths,
    )
    return run_dir, contract, partial_csv


def test_resume_validation_rejects_contract_or_output_hash_drift(tmp_path: Path) -> None:
    run_dir, contract, partial_csv = _materialize_resumable_result(
        tmp_path,
        include_nll=False,
    )

    resumed = evaluator.load_resumable_result(run_dir=run_dir, contract=contract)
    assert resumed is not None
    assert resumed["metrics"]["partial_n"] == 6

    with pytest.raises(RuntimeError, match="contract"):
        evaluator.load_resumable_result(
            run_dir=run_dir,
            contract={**contract, "checkpoint_sha256": "b" * 64},
        )

    partial_csv.write_text(
        "design_score_e_zero_temperature,log10_enrichment,gc_fraction\n" "1.0,2.0,0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SHA-256"):
        evaluator.load_resumable_result(run_dir=run_dir, contract=contract)


@pytest.mark.parametrize(
    "metric_name",
    [
        "partial_n",
        "partial_test_degrees_of_freedom",
        "raw_pearson_r",
        "raw_pearson_p",
        "partial_r",
        "partial_p",
        "nll_n",
        "nll_mean_nats_per_nt",
        "nll_per_sequence_sd_sample_ddof1",
    ],
)
def test_resume_validation_recomputes_metrics_from_per_sequence_csv(
    tmp_path: Path,
    metric_name: str,
) -> None:
    run_dir, contract, _ = _materialize_resumable_result(tmp_path, include_nll=True)
    result_path = run_dir / "result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    observed = payload["metrics"][metric_name]
    payload["metrics"][metric_name] = (
        observed + 1 if isinstance(observed, int) else float(observed) + 0.125
    )
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match=rf"metric {metric_name} .*per-sequence CSV"):
        evaluator.load_resumable_result(run_dir=run_dir, contract=contract)
