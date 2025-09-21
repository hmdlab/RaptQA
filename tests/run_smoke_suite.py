#!/usr/bin/env python3
"""Lightweight smoke tests that exercise the major SELEX RBM workflows on toy data."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.eval import EvalRunConfig, run_from_config as run_eval_from_config
from selex_rbm.qubo import QuboRunConfig, run_from_config as run_qubo_from_config
from selex_rbm.utils import init_seed
TOY_DIR = ROOT / "toy_data_10"
FASTQ_DIR = ROOT / "toy_data_10_fastq"
TRAIN_CONFIG = ROOT / "config/toy_smoke.toml"
AMPLIFY_TOKEN_DEFAULT = "SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF"


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    print(f"[SMOKE] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=cwd or ROOT)


def find_latest_result() -> Path:
    candidates = sorted(
        (p for p in TOY_DIR.glob("Result_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No Result_* directories found under toy_data_10")
    return candidates[0]


def latest_epoch(run_dir: Path) -> int:
    ckpts = sorted(run_dir.glob("checkpoint_epoch_*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {run_dir}")
    last = max(ckpts, key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    return int(re.search(r"(\d+)", last.stem).group(1))


def ensure_training() -> Path:
    print("[SMOKE] Ensuring training artefacts exist")
    run_cmd([
        sys.executable,
        "-m",
        "selex_rbm.cli.train",
        "--config",
        str(TRAIN_CONFIG),
        "--no-config-copy",
    ])
    return find_latest_result()


def run_evaluation(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Running evaluation")
    cfg = EvalRunConfig(
        data_dir=TOY_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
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
    )
    return run_eval_from_config(cfg)


def run_qubo(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Running QUBO conversion")
    token = os.environ.get("AMPLIFY_TOKEN_SQBM", AMPLIFY_TOKEN_DEFAULT)
    out_dir = run_dir / "qubo_smoke"
    cfg = QuboRunConfig(
        data_dir=TOY_DIR,
        checkpoint_dir=run_dir,
        epoch=epoch,
        token=token,
        weight_constraint=0.5,
        top_k=50,
        near_k=5,
        timeout_ms=2000,
        max_hiddens=0,
        num_solves=5,
        output_dir=out_dir,
    )
    return run_qubo_from_config(cfg)


def run_sample_rbm(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Sampling RBM")
    from selex_rbm.legacy import sample_rbm as mod

    mod.DATA_DIR = TOY_DIR
    mod.CKPT_DIR = run_dir
    mod.EPOCH = epoch
    mod.CKPT_PATH = run_dir / f"checkpoint_epoch_{epoch}.pth"
    mod.BETA_IDX = -1
    mod.N_SAMPLES = 500
    mod.TOP_X = 50
    mod.TOP_Y = 5
    mod.BURN_IN = 20
    mod.IGNORE_G = False
    out_dir = mod.get_out_dir(mod.CKPT_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    mod.OUT_DIR = out_dir
    mod.main()
    return out_dir


def run_qubo_contribution(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Calculating QUBO contributions")
    from selex_rbm.legacy import calculate_qubo_contribution as mod

    mod.DATA_DIR = TOY_DIR
    mod.CKPT_DIR = run_dir
    mod.EPOCH = epoch
    mod.CKPT_PATH = run_dir / f"checkpoint_epoch_{epoch}.pth"
    out_dir = mod.build_out_dir(run_dir, epoch=epoch)
    mod.OUT_DIR = out_dir

    final_round_csv = sorted(TOY_DIR.glob("*R.csv"))[-1]
    df = pd.read_csv(final_round_csv)
    seqs = [s.replace("T", "U") for s in df["Aptamer_sequence"].head(3)]
    mod.INPUT_SEQUENCES = seqs
    mod.main()
    return out_dir


def run_energy_vs_enrichment(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting energy vs enrichment")
    from selex_rbm.legacy import plot_energy_vs_enrichment as mod

    mod.DATA_DIR = TOY_DIR
    mod.CKPT_DIR = run_dir
    mod.EPOCH = epoch
    mod.CKPT_PATH = run_dir / f"checkpoint_epoch_{epoch}.pth"
    mod.SPLIT_JSON = TOY_DIR / "split_info.json"
    mod.FASTQ_DATA_DIR = FASTQ_DIR
    mod.FINAL_ROUND = 8
    mod.PREV_ROUND = 7
    mod.SEQ_LEN = 10
    mod.ALPHABET_SIZE = 4
    mod.VISIBLE_UNITS = mod.SEQ_LEN * mod.ALPHABET_SIZE
    mod.ALPHABET_MAP = {n: i for i, n in enumerate("ACGU")}
    mod.BATCH_SIZE = 128
    mod.MIN_READ_COUNT_PREV = 1
    mod.MIN_READ_COUNT_FINAL = 1
    mod.OUTPUT_DIR = run_dir / "plots_energy"
    mod.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mod.main()
    return mod.OUTPUT_DIR


def run_qubo_metrics(run_dir: Path, qubo_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting QUBO metrics")
    from selex_rbm.legacy import plot_qubo_metrics as mod

    csv_files = sorted(qubo_dir.glob("qubo_solutions_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No QUBO solutions found in {qubo_dir}")
    csv_path = csv_files[-1]

    mod.CHECKPOINT_DIR = run_dir
    mod.PLOT_CONFIG["csv_file_path"] = csv_path
    mod.PLOT_CONFIG["checkpoint_path"] = run_dir / f"checkpoint_epoch_{epoch}.pth"
    mod.PLOT_CONFIG["data_dir"] = TOY_DIR
    mod.PLOT_CONFIG["seq_length"] = 10
    mod.PLOT_CONFIG["alphabet_size"] = 4
    mod.PLOT_CONFIG["n_hid_e"] = 20
    mod.PLOT_CONFIG["initial_round"] = 6
    mod.PLOT_CONFIG["final_round"] = 8
    mod.PLOT_CONFIG["num_random_seqs"] = 200
    mod.PLOT_CONFIG["batch_size"] = 128
    mod.VISIBLE_UNITS = mod.PLOT_CONFIG["seq_length"] * mod.PLOT_CONFIG["alphabet_size"]
    out_dir = run_dir / "plots_qubo"
    out_dir.mkdir(parents=True, exist_ok=True)
    mod.PLOT_OUTPUT_DIR = out_dir
    mod.main()
    return out_dir


def run_hidden_plots(run_dir: Path, epoch: int) -> Path:
    print("[SMOKE] Plotting RBM hidden units")
    from selex_rbm.legacy import plot_rbm_hidden as mod

    mod.DATA_DIR = TOY_DIR
    mod.CKPT_DIR = run_dir
    mod.EPOCH = epoch
    mod.CKPT_DIR_SINGLE = run_dir / "pretrainE"
    mod.CKPT_PATH = run_dir / f"checkpoint_epoch_{epoch}.pth"
    mod.OUT_DIR = run_dir / "hidden_units"
    mod.OUT_DIR.mkdir(parents=True, exist_ok=True)
    mod.MAX_UNITS = 10
    mod.main()
    return mod.OUT_DIR


def run_diversity_plots(qubo_dir: Path) -> Path:
    print("[SMOKE] Visualising sequence diversity")
    from selex_rbm.legacy import visualize_sequence_diversity as mod

    csv_files = sorted(qubo_dir.glob("qubo_solutions_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No QUBO solutions found in {qubo_dir}")
    csv_path = csv_files[-1]

    mod.INPUT_CSV_PATH = str(csv_path)
    mod.OUTPUT_FILE_PREFIX = "diversity_smoke"
    mod.main()
    return Path(str(csv_path)).parent


def main() -> None:
    init_seed(123)
    run_dir = ensure_training()
    epoch = latest_epoch(run_dir)

    eval_dir = run_evaluation(run_dir, epoch)
    qubo_dir = run_qubo(run_dir, epoch)
    sample_dir = run_sample_rbm(run_dir, epoch)
    contrib_dir = run_qubo_contribution(run_dir, epoch)
    energy_dir = run_energy_vs_enrichment(run_dir, epoch)
    qubo_plot_dir = run_qubo_metrics(run_dir, qubo_dir, epoch)
    hidden_dir = run_hidden_plots(run_dir, epoch)
    diversity_dir = run_diversity_plots(qubo_dir)

    print("[SMOKE] Completed successfully")
    for label, path in [
        ("training", run_dir),
        ("evaluation", eval_dir),
        ("qubo", qubo_dir),
        ("sampling", sample_dir),
        ("contribution", contrib_dir),
        ("energy_vs_enrichment", energy_dir),
        ("qubo_metrics", qubo_plot_dir),
        ("hidden_units", hidden_dir),
        ("diversity", diversity_dir),
    ]:
        print(f"  - {label}: {path}")


if __name__ == "__main__":
    main()
