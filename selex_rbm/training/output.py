"""Output directory helpers for training runs."""

from __future__ import annotations

from pathlib import Path

from selex_rbm.config import TrainingConfig


def derive_result_directory(cfg: TrainingConfig) -> Path:
    """Return the default ``Result_*`` output directory for a training config."""

    if cfg.outputs.output_dir:
        return Path(cfg.outputs.output_dir).expanduser()

    pre = cfg.pretrain
    main = cfg.main

    param_str = (
        f"lrMain{main.lr_main}_lrBeta{main.lr_beta}"
        f"_l1sq{main.l1_square_lambda}_betaReg{main.beta_reg_lambda}"
    )

    if pre.enable_E or pre.enable_G:
        param_str += (
            f"_lrE{pre.lr_E}_lrG{pre.lr_G}"
            f"_useE{pre.enable_E}_useG{pre.enable_G}_Npre{pre.top_k}"
            f"_epE{pre.epochs_E}_epG_{pre.epochs_G}_cdPre{pre.cd_k}"
        )

    param_str += (
        f"_epMain{main.epochs}_usePCD{main.use_pcd}"
        f"_hE{pre.hidden_factor_E}_hG{pre.hidden_factor_G}_batch{main.batch_size}"
        f"_pctStart{main.pct_start}_divFactor{main.div_factor}"
        f"_finalDiv{main.final_div_factor}_threePhase{main.three_phase}"
    )

    return Path(cfg.data.data_dir).expanduser() / f"Result_{param_str}"


__all__ = ["derive_result_directory"]
