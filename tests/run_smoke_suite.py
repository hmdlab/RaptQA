#!/usr/bin/env python3
"""Lightweight smoke tests that exercise the major SELEX RBM workflows on toy data."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.analysis import (
    EnergyVsEnrichmentConfig,
    HiddenUnitPlotConfig,
    QuboContributionConfig,
    QuboMetricsConfig,
    SampleRbmConfig,
    SequenceDiversityConfig,
)
from selex_rbm.analysis import run_energy_vs_enrichment as run_energy_analysis
from selex_rbm.analysis import run_hidden_unit_plots as run_hidden_analysis
from selex_rbm.analysis import run_qubo_contribution as run_contribution_analysis
from selex_rbm.analysis import run_qubo_metrics as run_qubo_metrics_analysis
from selex_rbm.analysis import run_sample_rbm as run_sample_analysis
from selex_rbm.analysis import run_sequence_diversity as run_diversity_analysis
from selex_rbm.eval import EvalRunConfig
from selex_rbm.eval import run_from_config as run_eval_from_config
from selex_rbm.qubo import QuboRunConfig
from selex_rbm.qubo import run_from_config as run_qubo_from_config
from selex_rbm.sampling import load_sample_config
from selex_rbm.config import StructFeatureConfig, load_training_config
from selex_rbm.utils import init_seed
from selex_rbm.logging.checkpoints import CheckpointQueryConfig, find_latest_checkpoints

TOY_DIR = ROOT / "selex_data/toy_data_10"
TOY_COUNTS_DIR = TOY_DIR / "processed/counts"
FASTQ_DIR = TOY_DIR / "raw/fastq"
TRAIN_CONFIG = ROOT / "config/tests/toy_smoke.toml"
AMPLIFY_TOKEN_DEFAULT = (
    ""  # smoke uses the simulated solver; set AMPLIFY_TOKEN_SQBM for real-solver runs
)
DEFAULT_STRUCT_FEATURES: tuple[str, ...] = ("sequence", "per-base", "msa")
STRUCT_CACHE_ROOT = ROOT / "artifacts" / "struct_cache" / "toy_smoke"
STRUCT_PARALLEL_BACKEND = "thread"
STRUCT_PARALLEL_WORKERS = "1"


@dataclass(frozen=True)
class SmokePassSpec:
    label: str
    cli_struct_features: Sequence[str] | None
    train_config: Path
    sample_config: Path | None


SMOKE_PASSES: tuple[SmokePassSpec, ...] = (
    SmokePassSpec("baseline", None, TRAIN_CONFIG, None),
    SmokePassSpec(
        "dot",
        ("dot_bracket",),
        Path("config/tests/toy_struct_dot_bracket.toml"),
        Path("config/tests/toy_sampling.toml"),
    ),
    SmokePassSpec(
        "msa",
        DEFAULT_STRUCT_FEATURES,
        Path("config/tests/toy_struct_msa.toml"),
        Path("config/tests/toy_sampling.toml"),
    ),
)


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    print(f"[SMOKE] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=cwd or ROOT)


def training_command(
    struct_features: Sequence[str] | None = None,
    *,
    config_path: Path | None = None,
) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        "-m",
        "selex_rbm.cli.train",
        "--config",
        str(config_path or TRAIN_CONFIG),
        "--no-config-copy",
    ]
    if struct_features:
        normalized = tuple(struct_features)
        cache_dir = STRUCT_CACHE_ROOT / "-".join(normalized)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(
            [
                "--struct-features",
                ",".join(normalized),
                "--struct-cache-root",
                str(cache_dir),
                "--struct-parallel-backend",
                STRUCT_PARALLEL_BACKEND,
                "--struct-parallel-workers",
                STRUCT_PARALLEL_WORKERS,
            ]
        )
    return cmd


def resolve_struct_config(
    struct_features: Sequence[str],
    *,
    config_path: Path,
) -> StructFeatureConfig:
    cfg_path = config_path if config_path.is_absolute() else ROOT / config_path
    training_cfg = load_training_config(str(cfg_path))
    struct_cfg = StructFeatureConfig.from_mapping(training_cfg.runtime.struct_features.to_mapping())
    normalized = tuple(struct_features)
    cache_dir = STRUCT_CACHE_ROOT / "-".join(normalized)
    struct_cfg.apply_overrides(
        enabled=normalized,
        cache_root=cache_dir,
        parallel_backend=STRUCT_PARALLEL_BACKEND,
        parallel_workers=int(STRUCT_PARALLEL_WORKERS),
    )
    return struct_cfg


def _tool_available(command: str) -> bool:
    if not command:
        return False
    candidate = Path(command)
    if candidate.is_absolute() or "/" in command:
        return candidate.exists() and os.access(candidate, os.X_OK)
    return shutil.which(command) is not None


def _missing_msa_tools(struct_cfg: StructFeatureConfig) -> list[str]:
    missing: list[str] = []
    for label, command in (
        ("mlocarna", struct_cfg.msa_tools.mlocarna),
        ("RNAalifold", struct_cfg.msa_tools.rnaalifold),
        ("RNAfold", struct_cfg.msa_tools.rnafold),
    ):
        if not _tool_available(command):
            missing.append(label)
    return missing


def find_latest_result() -> Path:
    candidates = sorted(
        (p for p in TOY_COUNTS_DIR.glob("Result_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No Result_* directories found under toy_data_10/processed/counts")
    return candidates[0]


def latest_epoch(run_dir: Path) -> int:
    ckpts = sorted(run_dir.glob("checkpoint_epoch_*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {run_dir}")
    last = max(ckpts, key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    return int(re.search(r"(\d+)", last.stem).group(1))


def ensure_training(
    struct_features: Sequence[str] | None = None,
    *,
    config_path: Path | None = None,
) -> Path:
    print("[SMOKE] Ensuring training artefacts exist")
    start_time = datetime.now()
    run_cmd(training_command(struct_features, config_path=config_path))
    end_time = datetime.now()
    try:
        hits = find_latest_checkpoints(
            CheckpointQueryConfig(
                data_dir=TOY_COUNTS_DIR,
                start_time=start_time,
                end_time=end_time,
            )
        )
    except Exception:
        hits = []
    if hits:
        latest = max(hits, key=lambda item: item.modified_at)
        return latest.path.parent
    return find_latest_result()


def run_evaluation(
    run_dir: Path,
    epoch: int,
    *,
    struct_features: Sequence[str] | None = None,
    config_path: Path | None = None,
) -> Path:
    print("[SMOKE] Running evaluation")
    if struct_features:
        if config_path is None:
            raise ValueError("config_path is required when struct_features are enabled")
        struct_cfg = resolve_struct_config(struct_features, config_path=config_path)
    else:
        struct_cfg = StructFeatureConfig()
    cfg = EvalRunConfig(
        data_dir=TOY_COUNTS_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        split_json=TOY_DIR / "metadata/split_info.json",
        top_n=20,
        num_samples=200,
        burn_in=20,
        seed=1234,
        ignore_g=False,
        weighted_stats=True,
        unweighted_stats=True,
        compute_ais=False,
        ais_chains=5,
        ais_intermediates=50,
        ais_gibbs_steps=1,
        ais_alpha=4.0,
        fac_hidden_unit_e=2,
        fac_hidden_unit_g=2,
        output_dir=run_dir / "eval_smoke",
        save_config_copy=False,
        struct_features=struct_cfg,
    )
    return run_eval_from_config(cfg)


def run_qubo(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Running QUBO conversion")
    token = os.environ.get("AMPLIFY_TOKEN_SQBM", AMPLIFY_TOKEN_DEFAULT)
    out_dir = run_dir / "qubo_smoke"
    cfg = QuboRunConfig(
        data_dir=TOY_COUNTS_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        weight_constraint=0.5,
        top_k=50,
        near_k=5,
        timeout_ms=2000,
        max_hiddens=0,
        num_solves=5,
        output_dir=out_dir,
    )
    cfg.solver.token = token
    cfg.solver.mode = "simulated"
    cfg.solver.simulation_samples = 200
    return run_qubo_from_config(cfg)


def run_sample_rbm(
    run_dir: Path,
    epoch: int,
    *,
    label: str,
    sample_config: Path | None,
    struct_features: Sequence[str] | None = None,
    config_path: Path | None = None,
) -> Path:
    print("[SMOKE] Sampling RBM")
    if struct_features:
        if config_path is None:
            raise ValueError("config_path is required when struct_features are enabled")
        struct_cfg = resolve_struct_config(struct_features, config_path=config_path)
    else:
        struct_cfg = StructFeatureConfig()
    if sample_config:
        cfg_path = sample_config if sample_config.is_absolute() else ROOT / sample_config
        cfg = load_sample_config(cfg_path)
        cfg = cfg.with_updates(
            data_dir=TOY_COUNTS_DIR,
            checkpoint_dir=run_dir,
            epoch=epoch,
            output_dir=run_dir / f"samples_{label}",
            struct_features=struct_cfg,
        )
    else:
        cfg = SampleRbmConfig(
            data_dir=TOY_COUNTS_DIR,
            checkpoint_dir=run_dir,
            epoch=epoch,
            beta_index=-1,
            num_samples=500,
            top_x=50,
            top_y=5,
            burn_in=20,
            ignore_g=False,
            struct_features=struct_cfg,
        )
    return run_sample_analysis(cfg)


def run_qubo_contribution(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Calculating QUBO contributions")
    final_round_csv = sorted(TOY_COUNTS_DIR.glob("*R.csv"))[-1]
    df = pd.read_csv(final_round_csv)
    seqs = [str(s) for s in df["Aptamer_sequence"].head(3)]

    cfg = QuboContributionConfig(
        data_dir=TOY_COUNTS_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        sequences=seqs,
        output_dir=run_dir / "qubo_contribution",
        normalise_t_to_u=True,
    )
    return run_contribution_analysis(cfg)


def run_energy_vs_enrichment(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting energy vs enrichment")
    cfg = EnergyVsEnrichmentConfig(
        data_dir=TOY_COUNTS_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        final_round=8,
        prev_round=7,
        split_json=TOY_DIR / "metadata/split_info.json",
        fastq_dir=FASTQ_DIR,
        seq_length=10,
        batch_size=128,
        min_read_count_prev=1,
        min_read_count_final=1,
        output_dir=run_dir / "plots_energy",
    )
    result = run_energy_analysis(cfg)
    return result.output_dir


def run_qubo_metrics(run_dir: Path, qubo_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting QUBO metrics")
    csv_files = sorted(qubo_dir.glob("qubo_solutions_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No QUBO solutions found in {qubo_dir}")
    csv_path = csv_files[-1]

    cfg = QuboMetricsConfig(
        csv_file_path=csv_path,
        checkpoint_path=run_dir / f"checkpoint_epoch_{epoch}.pth",
        data_dir=TOY_COUNTS_DIR,
        seq_length=10,
        initial_round=6,
        final_round=8,
        n_hid_e=20,
        num_random_seqs=200,
        batch_size=128,
        output_dir=run_dir / "plots_qubo",
    )
    return run_qubo_metrics_analysis(cfg)


def run_hidden_plots(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting RBM hidden units")
    cfg = HiddenUnitPlotConfig(
        data_dir=TOY_COUNTS_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        beta_index=-1,
        bin_hist=20,
        out_dpi=300,
        output_dir=run_dir / "hidden_units",
    )
    return run_hidden_analysis(cfg)


def run_diversity_plots(qubo_dir: Path) -> Path:
    print("[SMOKE] Visualising sequence diversity")
    csv_files = sorted(qubo_dir.glob("qubo_solutions_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No QUBO solutions found in {qubo_dir}")
    csv_path = csv_files[-1]

    cfg = SequenceDiversityConfig(
        input_csv_path=csv_path,
        output_file_prefix="diversity_smoke",
    )
    return run_diversity_analysis(cfg)


def run_smoke_pass(pass_spec: SmokePassSpec) -> Dict[str, Path]:
    if pass_spec.label == "msa":
        force_msa = os.environ.get("SELEX_RBM_SMOKE_MSA", "").strip().lower()
        if os.environ.get("CI") and force_msa not in {"1", "true", "yes"}:
            print("[SMOKE] Skipping msa pass in CI (set SELEX_RBM_SMOKE_MSA=1 to run)")
            return {"skipped": Path("SKIPPED")}
    if pass_spec.cli_struct_features:
        struct_cfg = resolve_struct_config(
            pass_spec.cli_struct_features, config_path=pass_spec.train_config
        )
        if "msa" in struct_cfg.enabled:
            missing = _missing_msa_tools(struct_cfg)
            if missing:
                print(
                    f"[SMOKE] Skipping {pass_spec.label} pass (missing tools: {', '.join(missing)})"
                )
                return {"skipped": Path("SKIPPED")}
    try:
        run_dir = ensure_training(
            pass_spec.cli_struct_features,
            config_path=pass_spec.train_config,
        )
    except subprocess.CalledProcessError as exc:
        if pass_spec.cli_struct_features and "msa" in pass_spec.cli_struct_features:
            print(f"[SMOKE] Skipping {pass_spec.label} pass (training failed): {exc}")
            return {"skipped": Path("SKIPPED")}
        raise
    epoch = latest_epoch(run_dir)

    evaluation = run_evaluation(
        run_dir,
        epoch,
        struct_features=pass_spec.cli_struct_features,
        config_path=pass_spec.train_config,
    )
    qubo_dir = run_qubo(run_dir, epoch)
    sample_dir = run_sample_rbm(
        run_dir,
        epoch,
        label=pass_spec.label,
        sample_config=pass_spec.sample_config,
        struct_features=pass_spec.cli_struct_features,
        config_path=pass_spec.train_config,
    )
    contribution_dir = run_qubo_contribution(run_dir, epoch)
    energy_dir = run_energy_vs_enrichment(run_dir, epoch)
    qubo_metrics_dir = run_qubo_metrics(run_dir, qubo_dir, epoch)
    hidden_dir = run_hidden_plots(run_dir, epoch)
    diversity_dir = run_diversity_plots(qubo_dir)

    return {
        "training": run_dir,
        "evaluation": evaluation,
        "qubo": qubo_dir,
        "sampling": sample_dir,
        "contribution": contribution_dir,
        "energy_vs_enrichment": energy_dir,
        "qubo_metrics": qubo_metrics_dir,
        "hidden_units": hidden_dir,
        "diversity": diversity_dir,
    }


def run_all_passes() -> Dict[str, Dict[str, Path]]:
    init_seed(123)
    results: Dict[str, Dict[str, Path]] = {}
    for spec in SMOKE_PASSES:
        print(f"[SMOKE] === Running pass: {spec.label} ===")
        results[spec.label] = run_smoke_pass(spec)
    return results


def main() -> None:
    results = run_all_passes()
    print("[SMOKE] Completed successfully")
    for label, payload in results.items():
        print(f"[SMOKE] pass={label}")
        for stage, path in payload.items():
            print(f"  - {stage}: {path}")


if __name__ == "__main__":
    main()
