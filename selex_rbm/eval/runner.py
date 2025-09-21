"""Bridges the modern evaluation CLI with the legacy implementation."""

from __future__ import annotations

import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

from selex_rbm.config import write_toml_config
from selex_rbm.legacy import eval_selex_rbm as _legacy_eval

from .config import EvalRunConfig


def _discover_single_checkpoint(checkpoint_dir: Path) -> Path:
    candidate = checkpoint_dir / "pretrainE" / "pretrained_E_in_BetaPottsRBM.pth"
    if candidate.is_file():
        return candidate
    matches = list(checkpoint_dir.glob("**/pretrained_E_in_BetaPottsRBM.pth"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "Could not locate 'pretrained_E_in_BetaPottsRBM.pth' under "
        f"{checkpoint_dir}. Please specify 'single_checkpoint' explicitly."
    )


def _extract_hidden_factor(path: Path, pattern: str, fallback: Optional[int]) -> int:
    if fallback is not None:
        return fallback
    match = re.search(pattern, str(path))
    if match:
        return int(match.group(1))
    raise ValueError(
        "Unable to infer hidden-unit factor from checkpoint path; "
        "please set 'fac_hidden_unit_e' and 'fac_hidden_unit_g' explicitly."
    )


def _serialize_config(cfg: EvalRunConfig) -> Dict[str, Dict[str, object]]:
    resolved = asdict(cfg)

    def _maybe_str(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        return value

    return {
        "paths": {
            key: _maybe_str(resolved[key])
            for key in (
                "data_dir",
                "checkpoint_dir",
                "single_checkpoint",
                "split_json",
                "output_dir",
                "summary_path",
            )
            if resolved.get(key) is not None
        },
        "evaluation": {
            key: resolved.get(key)
            for key in (
                "epoch",
                "ignore_g",
                "weighted_stats",
                "unweighted_stats",
                "top_n",
                "num_samples",
                "burn_in",
                "seed",
                "fac_hidden_unit_e",
                "fac_hidden_unit_g",
                "frequency_already_log",
            )
            if resolved.get(key) is not None
        },
        "ais": {
            "compute": resolved.get("compute_ais"),
            "chains": resolved.get("ais_chains"),
            "intermediates": resolved.get("ais_intermediates"),
            "gibbs_steps": resolved.get("ais_gibbs_steps"),
            "alpha": resolved.get("ais_alpha"),
        },
        "runtime": {
            "config_path": _maybe_str(resolved.get("config_path")),
            "save_config_copy": resolved.get("save_config_copy"),
        },
    }


def run_from_config(cfg: EvalRunConfig) -> Path:
    """Execute the legacy evaluation pipeline with the supplied configuration."""

    legacy = _legacy_eval

    data_dir = cfg.data_dir
    checkpoint_dir = cfg.checkpoint_dir
    epoch = cfg.epoch

    single_ckpt = cfg.single_checkpoint or _discover_single_checkpoint(checkpoint_dir)
    split_json = cfg.split_json or data_dir / "split_info.json"

    fac_e = _extract_hidden_factor(checkpoint_dir, r"_hE(\d+)_", cfg.fac_hidden_unit_e)
    fac_g = _extract_hidden_factor(checkpoint_dir, r"_hG(\d+)", cfg.fac_hidden_unit_g)

    frequency_already_log = (
        cfg.frequency_already_log
        if cfg.frequency_already_log is not None
        else data_dir.name.lower().endswith("log")
    )

    if cfg.compute_ais:
        suffix_base = (
            f"_AIS_K{cfg.ais_intermediates}_M{cfg.ais_chains}_S{cfg.ais_gibbs_steps}_alpha{cfg.ais_alpha}"
        )
    else:
        suffix_base = ""

    suffix = suffix_base + ("_Eonly" if cfg.ignore_g else "")

    result_dir = (
        cfg.output_dir
        if cfg.output_dir is not None
        else checkpoint_dir
        / f"eval_epoch_{epoch}_topN_{cfg.top_n}_samples_{cfg.num_samples}{suffix}"
    )
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    summary_path = cfg.summary_path or (result_dir / "evaluation_summary.txt")

    # Apply configuration to the legacy module
    legacy.IGNORE_G = cfg.ignore_g
    legacy.DO_W = cfg.weighted_stats
    legacy.DO_UW = cfg.unweighted_stats
    legacy.COMPUTE_AIS = cfg.compute_ais
    legacy.N_AIS_CHAINS = cfg.ais_chains
    legacy.K_AIS_INTERMEDIATE_DISTRIBUTIONS = cfg.ais_intermediates
    legacy.S_AIS_GIBBS_STEPS = cfg.ais_gibbs_steps
    legacy.AIS_BETA_SCHEDULE_ALPHA = cfg.ais_alpha

    legacy.TOP_N = cfg.top_n
    legacy.NUM_SAMPLES = cfg.num_samples
    legacy.BURN_IN = cfg.burn_in
    legacy.SEED = cfg.seed

    legacy.DATA_DIR = data_dir
    legacy.CKPT_DIR = checkpoint_dir
    legacy.CKPT_DIR_SINGLE = single_ckpt.parent
    legacy.EPOCH = epoch

    legacy.FAC_HIDDEN_UNIT_E = fac_e
    legacy.FAC_HIDDEN_UNIT_G = fac_g
    legacy.FREQ_ALREADY_LOG = frequency_already_log

    legacy.SPLIT_JSON = split_json
    legacy.SINGLE_CKPT = single_ckpt
    legacy.POTTS_CKPT = checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"

    legacy.RESULT_DIR_SUFFIX_BASE = suffix_base
    legacy.RESULT_DIR_SUFFIX = suffix
    legacy.RESULT_DIR = result_dir
    legacy.SUMMARY_TXT = Path(summary_path)

    legacy.REQUIRED_FILES_DICT = {
        "SingleBetaRBM Ckpt": legacy.SINGLE_CKPT,
        "BetaPottsRBM Ckpt": legacy.POTTS_CKPT,
        "Split JSON": legacy.SPLIT_JSON,
    }
    legacy._summary_messages = []

    output_dir = legacy.RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.config_path and cfg.save_config_copy:
        dst = output_dir / cfg.config_path.name
        if cfg.config_path.resolve() != dst.resolve():
            shutil.copy(cfg.config_path, dst)

    resolved_config = cfg.with_updates(
        single_checkpoint=legacy.SINGLE_CKPT,
        split_json=legacy.SPLIT_JSON,
        output_dir=output_dir,
        summary_path=legacy.SUMMARY_TXT,
        fac_hidden_unit_e=legacy.FAC_HIDDEN_UNIT_E,
        fac_hidden_unit_g=legacy.FAC_HIDDEN_UNIT_G,
        frequency_already_log=legacy.FREQ_ALREADY_LOG,
    )
    write_toml_config(_serialize_config(resolved_config), output_dir / "eval_config_resolved.toml")

    legacy.main()
    return output_dir


__all__ = ["run_from_config"]
