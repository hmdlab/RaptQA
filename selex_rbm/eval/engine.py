"""Evaluation engine orchestrating SELEX RBM checkpoint analysis."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, shapiro, spearmanr, ttest_rel, wilcoxon

from selex_rbm.config import write_toml_config
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.models import (
    BetaPottsRBM,
    SingleBetaRBM,
    onehot_to_rna_seq,
    sample_from_rbm,
    sample_from_single_rbm,
)
from selex_rbm.utils import pick_free_gpu

from .config import (
    EvalRunConfig,
    discover_single_checkpoint,
    extract_hidden_factor,
    serialise_eval_config,
)
from .metrics import (
    AggregatedMetrics,
    MetricSamples,
    calculate_overlap_ratio,
    collapse_potts_to_single,
    compute_ais_log_likelihood_temperature_annealing,
    compute_single_metrics,
    d_cohen_z,
    format_p_value,
    get_magnitude_description,
    rank_biserial,
    recommend_statistical_test,
    weighted_cohens_d,
    weighted_mean,
    weighted_paired_ttest,
    weighted_wilcoxon_signedrank_test,
)
from .reporting import EvalReporter
from .visuals import (
    plot_difference_histogram,
    plot_model_scatter,
    plot_overlap_curve,
    scatter_plot_metrics_vs_rc,
)


@dataclass
class EvaluationResult:
    """Represents the artefacts produced by an evaluation run."""

    output_dir: Path
    summary_path: Path


def _load_split_indices_and_seqs(
    dataset: RnaSeqBetaDataset, split_json_path: Path
) -> Tuple[List[int], List[int], set[str], set[str]]:
    with split_json_path.open("r", encoding="utf-8") as f_json:
        split_data_info = json.load(f_json)

    train_sequences_set = set(split_data_info["train_seqs"])
    test_sequences_set = set(split_data_info["test_seqs"])

    train_data_indices: List[int] = []
    test_data_indices: List[int] = []

    for idx in range(len(dataset)):
        onehot_vis, _, _, _ = dataset.get_full_record(idx)
        if onehot_vis.dim() == 1:
            D_len = dataset.get_mode_length()
            Q_alpha = onehot_vis.numel() // D_len
            onehot_vis = onehot_vis.view(D_len, Q_alpha)
        seq_str = onehot_to_rna_seq(onehot_vis)
        if seq_str in test_sequences_set:
            test_data_indices.append(idx)
        elif seq_str in train_sequences_set:
            train_data_indices.append(idx)
        else:
            raise ValueError(
                f"Sequence '{seq_str}' at index {idx} not found in train or test sets."
            )

    return train_data_indices, test_data_indices, train_sequences_set, test_sequences_set


def _get_top_n_sequences_from_indices(
    dataset: RnaSeqBetaDataset,
    data_indices: Sequence[int],
    n_top_sequences: int,
) -> List[Tuple[int, str, float]]:
    candidates: List[Tuple[int, float, str]] = []
    for original_idx in data_indices:
        onehot_vis, _, read_count, _ = dataset.get_full_record(original_idx)
        if onehot_vis.dim() == 1:
            D_len = dataset.get_mode_length()
            Q_alpha = onehot_vis.numel() // D_len
            onehot_vis = onehot_vis.view(D_len, Q_alpha)
        seq_str = onehot_to_rna_seq(onehot_vis)
        candidates.append((original_idx, float(read_count), seq_str))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return [(idx, seq, rc) for idx, rc, seq in candidates[:n_top_sequences]]


def _get_tensors_from_indices(
    dataset: RnaSeqBetaDataset,
    data_indices: Sequence[int],
    target_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vis_tensors: List[torch.Tensor] = []
    beta_indices: List[int] = []
    for idx in data_indices:
        onehot_vis, beta_idx, _, _ = dataset.get_full_record(idx)
        vis_tensors.append(onehot_vis.unsqueeze(0))
        beta_indices.append(int(beta_idx))
    v_batch = torch.cat(vis_tensors, dim=0).to(target_device)
    b_batch = torch.tensor(beta_indices, dtype=torch.long, device=target_device)
    return v_batch, b_batch


def _copy_config_if_needed(cfg: EvalRunConfig, output_dir: Path) -> None:
    if cfg.config_path and cfg.save_config_copy:
        src = Path(cfg.config_path)
        dst = output_dir / src.name
        if src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())


def _ais_suffix(cfg: EvalRunConfig) -> str:
    if not cfg.compute_ais:
        return ""
    return f"_AIS_K{cfg.ais_intermediates}_M{cfg.ais_chains}_S{cfg.ais_gibbs_steps}_alpha{cfg.ais_alpha}"


class EvaluationEngine:
    """Coordinate model evaluation based on :class:`EvalRunConfig`."""

    def __init__(self, config: EvalRunConfig) -> None:
        self.config = config

    def _resolve_config(self) -> EvalRunConfig:
        cfg = self.config
        data_dir = Path(cfg.data_dir)
        checkpoint_dir = Path(cfg.checkpoint_dir)

        single_ckpt = (
            Path(cfg.single_checkpoint)
            if cfg.single_checkpoint
            else discover_single_checkpoint(checkpoint_dir)
        )
        split_json_path = Path(cfg.split_json) if cfg.split_json else (data_dir / "split_info.json")
        fac_e = extract_hidden_factor(checkpoint_dir, r"_hE(\d+)_", cfg.fac_hidden_unit_e)
        fac_g = extract_hidden_factor(checkpoint_dir, r"_hG(\d+)", cfg.fac_hidden_unit_g)
        freq_log = (
            cfg.frequency_already_log
            if cfg.frequency_already_log is not None
            else data_dir.name.lower().endswith("log")
        )

        suffix = _ais_suffix(cfg) + ("_Eonly" if cfg.ignore_g else "")
        default_output = (
            checkpoint_dir
            / f"eval_epoch_{cfg.epoch}_topN_{cfg.top_n}_samples_{cfg.num_samples}{suffix}"
        )
        output_dir = Path(cfg.output_dir or default_output)
        summary_path = Path(cfg.summary_path or (output_dir / "evaluation_summary.txt"))

        resolved = cfg.with_updates(
            single_checkpoint=single_ckpt,
            split_json=split_json_path,
            output_dir=output_dir,
            summary_path=summary_path,
            fac_hidden_unit_e=fac_e,
            fac_hidden_unit_g=fac_g,
            frequency_already_log=freq_log,
        )
        self.config = resolved
        return resolved

    def run(self) -> EvaluationResult:
        cfg = self._resolve_config()
        torch.set_grad_enabled(False)

        assert cfg.output_dir is not None
        assert cfg.summary_path is not None
        assert cfg.single_checkpoint is not None
        assert cfg.split_json is not None
        assert cfg.fac_hidden_unit_e is not None
        assert cfg.fac_hidden_unit_g is not None
        assert cfg.frequency_already_log is not None

        output_dir = cfg.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = cfg.summary_path
        reporter = EvalReporter(summary_path)

        single_ckpt_path = cfg.single_checkpoint
        fac_hidden_unit_e = cfg.fac_hidden_unit_e
        fac_hidden_unit_g = cfg.fac_hidden_unit_g
        freq_already_log = cfg.frequency_already_log

        _copy_config_if_needed(cfg, output_dir)
        resolved_toml_path = output_dir / "eval_config_resolved.toml"
        write_toml_config(serialise_eval_config(cfg), resolved_toml_path)

        reporter.log("=== Evaluation Script Start ===")
        reporter.log(f"Results dir: {output_dir}")
        reporter.log(f"[INFO] Using data_dir={cfg.data_dir}")
        reporter.log(f"[INFO] Using checkpoint_dir={cfg.checkpoint_dir}")

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        reporter.log(f"[INFO] Random seeds set to {cfg.seed}.")

        dataset = RnaSeqBetaDataset(str(cfg.data_dir))
        D_len = dataset.get_mode_length()
        num_betas = dataset.get_num_betas()
        reporter.log(
            f"[INFO] Loaded dataset with {len(dataset)} samples; rounds={dataset.get_rounds_sorted()}"
        )

        H_E_units = D_len * fac_hidden_unit_e
        H_G_units = D_len * fac_hidden_unit_g
        reporter.log(
            f"[INFO] Model dimensions: D={D_len}, H_E={H_E_units}, H_G={H_G_units}, num_betas={num_betas}"
        )

        device_str = pick_free_gpu()
        device = torch.device(device_str)
        reporter.log(f"[INFO] Using device: {device_str}")

        rc_sum_final_round = 0.0
        count_final_round = 0
        for i in range(len(dataset)):
            _, beta_idx, rc_val, _ = dataset.get_full_record(i)
            if beta_idx == num_betas - 1:
                if freq_already_log and rc_val > -np.inf:
                    rc_sum_final_round += float(np.power(10, rc_val))
                else:
                    rc_sum_final_round += float(rc_val)
                count_final_round += 1
        reporter.log(
            f"[INFO] Total raw read count (final round, {count_final_round} entries): {rc_sum_final_round:.2f}"
        )

        single_rbm = SingleBetaRBM(D_len, 4, H_E_units).to(device)
        ckpt_payload = torch.load(single_ckpt_path, map_location=device, weights_only=True)
        state_dict_full = ckpt_payload.get("model_state_dict", ckpt_payload)
        current_state = single_rbm.state_dict()
        filtered_state = {k: v for k, v in state_dict_full.items() if k in current_state}
        ignored_keys = sorted(set(state_dict_full) - set(filtered_state))
        if ignored_keys:
            reporter.log(f"[INFO] Ignoring unexpected keys in single-β checkpoint: {ignored_keys}")
        missing_keys = sorted(set(current_state) - set(filtered_state))
        if missing_keys:
            reporter.log(f"[WARNING] Missing keys when loading single-β checkpoint: {missing_keys}")
        single_rbm.load_state_dict(filtered_state, strict=False)
        single_rbm.eval()
        reporter.log(f"[INFO] Loaded single-β RBM from {single_ckpt_path}")

        potts_rbm = BetaPottsRBM(D_len, 4, H_E_units, num_betas, H_G_units).to(device)
        potts_state = torch.load(
            Path(cfg.checkpoint_dir) / f"checkpoint_epoch_{cfg.epoch}.pth", map_location=device
        )
        potts_rbm.load_state_dict(potts_state["model_state_dict"])
        potts_rbm.eval()
        reporter.log(f"[INFO] Loaded multi-β RBM epoch {cfg.epoch}")

        train_indices, test_indices, train_seq_set, test_seq_set = _load_split_indices_and_seqs(
            dataset, Path(cfg.split_json)
        )
        reporter.log(
            f"[INFO] Loaded split indices: train={len(train_indices)}, test={len(test_indices)}"
        )

        final_round_test_indices = [
            idx for idx in test_indices if dataset.get_full_record(idx)[1] == num_betas - 1
        ]
        if not final_round_test_indices:
            raise RuntimeError("No test data found for final round.")

        top_n_tuples = _get_top_n_sequences_from_indices(
            dataset, final_round_test_indices, cfg.top_n
        )
        if not top_n_tuples:
            raise RuntimeError(f"No Top-{cfg.top_n} sequences available.")

        top_indices = [t[0] for t in top_n_tuples]
        rc_weights = np.array([t[2] for t in top_n_tuples], dtype=np.float64)
        v_batch, b_batch = _get_tensors_from_indices(dataset, top_indices, device)

        recon_single, pseudo_single = compute_single_metrics(single_rbm, v_batch)
        collapsed_potts = collapse_potts_to_single(
            potts_rbm,
            int(b_batch[0].item()),
            include_g=not cfg.ignore_g,
            device=device,
        ).eval()
        recon_potts, pseudo_potts = compute_single_metrics(collapsed_potts, v_batch)

        ais_neg_single = ais_neg_potts = None
        ais_sem_single = ais_sem_potts = np.nan
        ais_neg_single_weighted = ais_neg_potts_weighted = np.nan
        if cfg.compute_ais:
            ais_tensor_single, sem_single = compute_ais_log_likelihood_temperature_annealing(
                single_rbm,
                v_batch,
                None,
                cfg.ais_chains,
                cfg.ais_intermediates,
                cfg.ais_gibbs_steps,
                cfg.ais_alpha,
                device,
                log_fn=reporter.log,
            )
            ais_tensor_potts, sem_potts = compute_ais_log_likelihood_temperature_annealing(
                potts_rbm,
                v_batch,
                b_batch,
                cfg.ais_chains,
                cfg.ais_intermediates,
                cfg.ais_gibbs_steps,
                cfg.ais_alpha,
                device,
                log_fn=reporter.log,
            )
            ais_neg_single = (-ais_tensor_single.cpu().numpy()) / D_len
            ais_neg_potts = (-ais_tensor_potts.cpu().numpy()) / D_len
            ais_sem_single = float(sem_single.cpu().item())
            ais_sem_potts = float(sem_potts.cpu().item())
            ais_neg_single_weighted = weighted_mean(ais_neg_single, rc_weights)
            ais_neg_potts_weighted = weighted_mean(ais_neg_potts, rc_weights)

        metric_samples_single = MetricSamples(
            reconstruction=recon_single,
            pseudo_neg_loglik=pseudo_single,
            ais_neg_loglik=ais_neg_single,
        )
        metric_samples_potts = MetricSamples(
            reconstruction=recon_potts,
            pseudo_neg_loglik=pseudo_potts,
            ais_neg_loglik=ais_neg_potts,
        )

        agg_single = AggregatedMetrics(
            recon_error_unweighted=float(np.nanmean(metric_samples_single.reconstruction)),
            recon_error_weighted=weighted_mean(metric_samples_single.reconstruction, rc_weights),
            pseudo_neglog_unweighted=float(np.nanmean(metric_samples_single.pseudo_neg_loglik)),
            pseudo_neglog_weighted=weighted_mean(
                metric_samples_single.pseudo_neg_loglik, rc_weights
            ),
            ais_neglog_unweighted=(
                float(np.nanmean(metric_samples_single.ais_neg_loglik))
                if metric_samples_single.ais_neg_loglik is not None
                else None
            ),
            ais_neglog_weighted=(
                ais_neg_single_weighted
                if metric_samples_single.ais_neg_loglik is not None
                else None
            ),
        )
        agg_potts = AggregatedMetrics(
            recon_error_unweighted=float(np.nanmean(metric_samples_potts.reconstruction)),
            recon_error_weighted=weighted_mean(metric_samples_potts.reconstruction, rc_weights),
            pseudo_neglog_unweighted=float(np.nanmean(metric_samples_potts.pseudo_neg_loglik)),
            pseudo_neglog_weighted=weighted_mean(
                metric_samples_potts.pseudo_neg_loglik, rc_weights
            ),
            ais_neglog_unweighted=(
                float(np.nanmean(metric_samples_potts.ais_neg_loglik))
                if metric_samples_potts.ais_neg_loglik is not None
                else None
            ),
            ais_neglog_weighted=(
                ais_neg_potts_weighted if metric_samples_potts.ais_neg_loglik is not None else None
            ),
        )

        reporter.log("")
        reporter.log_table(
            f"Top-{cfg.top_n} Sequences: Mean Performance Metrics",
            [
                "Model",
                "Recon Err (uw)",
                "Recon Err (w)",
                "Pseudo nll (uw)",
                "Pseudo nll (w)",
                "AIS neg-ll (uw)",
                "AIS neg-ll (w)",
            ],
            [
                [
                    "Single-β",
                    f"{agg_single.recon_error_unweighted:.4f}",
                    f"{agg_single.recon_error_weighted:.4f}",
                    f"{agg_single.pseudo_neglog_unweighted:.4f}",
                    f"{agg_single.pseudo_neglog_weighted:.4f}",
                    (
                        f"{agg_single.ais_neglog_unweighted:.4f} ± {ais_sem_single:.4f}"
                        if agg_single.ais_neglog_unweighted is not None
                        else "N/A"
                    ),
                    (
                        f"{agg_single.ais_neglog_weighted:.4f}"
                        if agg_single.ais_neglog_weighted is not None
                        else "N/A"
                    ),
                ],
                [
                    "Multi-β",
                    f"{agg_potts.recon_error_unweighted:.4f}",
                    f"{agg_potts.recon_error_weighted:.4f}",
                    f"{agg_potts.pseudo_neglog_unweighted:.4f}",
                    f"{agg_potts.pseudo_neglog_weighted:.4f}",
                    (
                        f"{agg_potts.ais_neglog_unweighted:.4f} ± {ais_sem_potts:.4f}"
                        if agg_potts.ais_neglog_unweighted is not None
                        else "N/A"
                    ),
                    (
                        f"{agg_potts.ais_neglog_weighted:.4f}"
                        if agg_potts.ais_neglog_weighted is not None
                        else "N/A"
                    ),
                ],
            ],
        )

        log_rc_for_corr = rc_weights if freq_already_log else np.log10(rc_weights + 1)
        correlation_rows: List[List[str]] = []
        metrics_for_corr = [
            (metric_samples_single.reconstruction, "Single ReconErr"),
            (metric_samples_potts.reconstruction, "Potts ReconErr"),
            (metric_samples_single.pseudo_neg_loglik, "Single PseudoNegLogPL"),
            (metric_samples_potts.pseudo_neg_loglik, "Potts PseudoNegLogPL"),
        ]
        if metric_samples_single.ais_neg_loglik is not None:
            metrics_for_corr.append((metric_samples_single.ais_neg_loglik, "Single AIS neg-logLL"))
        if metric_samples_potts.ais_neg_loglik is not None:
            metrics_for_corr.append((metric_samples_potts.ais_neg_loglik, "Potts AIS neg-logLL"))

        for values, label in metrics_for_corr:
            if values is None:
                continue
            valid = ~np.isnan(values) & ~np.isnan(log_rc_for_corr)
            if valid.sum() < 3:
                pearson_r = spearman_r = np.nan
                pearson_p = spearman_p = np.nan
            else:
                pearson_r, pearson_p = pearsonr(log_rc_for_corr[valid], values[valid])
                spearman_r, spearman_p = spearmanr(log_rc_for_corr[valid], values[valid])
            correlation_rows.append(
                [
                    label,
                    f"{pearson_r:+.3f}" if not np.isnan(pearson_r) else "N/A",
                    format_p_value(pearson_p),
                    f"{spearman_r:+.3f}" if not np.isnan(spearman_r) else "N/A",
                    format_p_value(spearman_p),
                ]
            )

        reporter.log_table(
            f"Correlation: Metrics vs. Read Count ( {'log10(RC+1)' if not freq_already_log else 'RC (log10-transformed)'} )",
            ["Metric", "Pearson r", "p-value", "Spearman ρ", "p-value"],
            correlation_rows,
        )

        scatter_plot_metrics_vs_rc(
            read_counts_for_x=rc_weights,
            recon_err_s=metric_samples_single.reconstruction,
            pseudo_neg_logpl_s=metric_samples_single.pseudo_neg_loglik,
            ais_neg_logll_s=metric_samples_single.ais_neg_loglik,
            recon_err_p=metric_samples_potts.reconstruction,
            pseudo_neg_logpl_p=metric_samples_potts.pseudo_neg_loglik,
            ais_neg_logll_p=metric_samples_potts.ais_neg_loglik,
            base_output_filename=output_dir / "scatter_freq_vs_metrics.png",
            total_rc_for_baseline=rc_sum_final_round,
            is_rc_log_transformed_input=freq_already_log,
            seq_len_for_norm=D_len,
            plot_title_prefix=f"Epoch {cfg.epoch} ",
        )

        diff_re = metric_samples_potts.reconstruction - metric_samples_single.reconstruction
        diff_pl = metric_samples_potts.pseudo_neg_loglik - metric_samples_single.pseudo_neg_loglik
        diff_ais = None
        if (
            metric_samples_single.ais_neg_loglik is not None
            and metric_samples_potts.ais_neg_loglik is not None
        ):
            diff_ais = metric_samples_potts.ais_neg_loglik - metric_samples_single.ais_neg_loglik

        _, p_shapiro_re = shapiro(diff_re) if len(diff_re) >= 3 else (np.nan, np.nan)
        _, p_shapiro_pl = shapiro(diff_pl) if len(diff_pl) >= 3 else (np.nan, np.nan)
        p_shapiro_ais = np.nan
        if diff_ais is not None and len(diff_ais) >= 3:
            _, p_shapiro_ais = shapiro(diff_ais)

        reporter.log("")
        reporter.log("=== Shapiro-Wilk Test for Normality of Differences (Potts - Single) ===")
        reporter.log(
            " Recon Error diff: p="
            + format_p_value(p_shapiro_re)
            + (" -> Reject normality" if p_shapiro_re < 0.05 else " -> Normality plausible")
        )
        reporter.log(
            " Pseudo neg-logPL diff: p="
            + format_p_value(p_shapiro_pl)
            + (" -> Reject normality" if p_shapiro_pl < 0.05 else " -> Normality plausible")
        )
        reporter.log(
            " AIS neg-logLL diff: p="
            + format_p_value(p_shapiro_ais)
            + (" -> Reject normality" if p_shapiro_ais < 0.05 else " -> Normality plausible")
        )

        reporter.log("")
        reporter.log("=== Recommended Statistical Test ===")
        reporter.log(
            " "
            + recommend_statistical_test(p_shapiro_re, "Reconstruction Error difference")
            + (" (weighted)" if cfg.weighted_stats else " (unweighted)")
        )
        reporter.log(
            " "
            + recommend_statistical_test(p_shapiro_pl, "Pseudo neg-logPL difference")
            + (" (weighted)" if cfg.weighted_stats else " (unweighted)")
        )
        if diff_ais is not None:
            reporter.log(
                " "
                + recommend_statistical_test(p_shapiro_ais, "AIS neg-logLL difference")
                + (" (weighted)" if cfg.weighted_stats else " (unweighted)")
            )

        tests_unweighted_t: List[List[str]] = []
        tests_unweighted_w: List[List[str]] = []
        tests_weighted_t: List[List[str]] = []
        tests_weighted_w: List[List[str]] = []
        metric_pairs: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
            (
                "Recon Error",
                diff_re,
                metric_samples_single.reconstruction,
                metric_samples_potts.reconstruction,
            ),
            (
                "Pseudo neg-logPL",
                diff_pl,
                metric_samples_single.pseudo_neg_loglik,
                metric_samples_potts.pseudo_neg_loglik,
            ),
        ]
        ais_single_vals: Optional[np.ndarray] = None
        ais_potts_vals: Optional[np.ndarray] = None
        if diff_ais is not None:
            ais_single_vals = metric_samples_single.ais_neg_loglik
            ais_potts_vals = metric_samples_potts.ais_neg_loglik
            if ais_single_vals is not None and ais_potts_vals is not None:
                metric_pairs.append(("AIS neg-logLL", diff_ais, ais_single_vals, ais_potts_vals))

        for name, diff, single_vals, potts_vals in metric_pairs:
            if diff is None or len(diff) < 2:
                continue
            if cfg.unweighted_stats:
                t_stat, p_val = ttest_rel(potts_vals, single_vals, nan_policy="omit")
                d_val = d_cohen_z(diff)
                tests_unweighted_t.append(
                    [
                        name,
                        f"{t_stat:+.3f}",
                        format_p_value(p_val),
                        f"{d_val:+.3f}",
                        get_magnitude_description(d_val, "d"),
                    ]
                )
            try:
                w_stat, p_w = wilcoxon(diff, nan_policy="propagate", zero_method="wilcox")
            except ValueError:
                w_stat, p_w = np.nan, np.nan
            rb = rank_biserial(diff)
            tests_unweighted_w.append(
                [
                    name,
                    f"{w_stat:.1f}" if not np.isnan(w_stat) else "N/A",
                    format_p_value(p_w),
                    f"{rb:+.3f}",
                    get_magnitude_description(rb, "r"),
                ]
            )
            if cfg.weighted_stats:
                t_stat_w, p_val_w, df_eff = weighted_paired_ttest(diff, rc_weights)
                d_weighted = weighted_cohens_d(diff, rc_weights)
                tests_weighted_t.append(
                    [
                        name,
                        f"{t_stat_w:+.3f} (df≈{df_eff:.1f})",
                        format_p_value(p_val_w),
                        f"{d_weighted:+.3f}",
                        get_magnitude_description(d_weighted, "d"),
                    ]
                )
            z_stat_w, p_w_weighted, rb_weighted = weighted_wilcoxon_signedrank_test(
                single_vals, potts_vals, rc_weights
            )
            tests_weighted_w.append(
                [
                    name,
                    f"{z_stat_w:+.3f}" if not np.isnan(z_stat_w) else "N/A",
                    format_p_value(p_w_weighted),
                    f"{rb_weighted:+.3f}",
                    get_magnitude_description(rb_weighted, "r"),
                ]
            )

        if tests_unweighted_t:
            reporter.log_table(
                "Paired t-test (Unweighted)",
                ["Metric", "t", "p-value", "Cohen's d", "Magnitude"],
                tests_unweighted_t,
            )
        if tests_unweighted_w:
            reporter.log_table(
                "Wilcoxon signed-rank (Unweighted)",
                ["Metric", "W", "p-value", "Rank-biserial", "Magnitude"],
                tests_unweighted_w,
            )
        if tests_weighted_t:
            reporter.log_table(
                "Weighted Paired t-test",
                ["Metric", "t", "p-value", "Cohen's d", "Magnitude"],
                tests_weighted_t,
            )
        if tests_weighted_w:
            reporter.log_table(
                "Weighted Wilcoxon signed-rank",
                ["Metric", "z", "p-value", "Rank-biserial", "Magnitude"],
                tests_weighted_w,
            )

        raw_counts = np.power(10, rc_weights) if freq_already_log else rc_weights
        plot_difference_histogram(
            diff_re,
            metric_name="Reconstruction Error",
            unit="/ Site",
            output_filename=output_dir / "hist_diff_recon_error.png",
        )
        plot_model_scatter(
            metric_samples_single.reconstruction,
            metric_samples_potts.reconstruction,
            metric_name="Reconstruction Error",
            unit="/ Site",
            output_filename=output_dir / "scatter_models_recon_error_linear.png",
            raw_read_counts_for_color=raw_counts,
            log_scale=False,
        )
        plot_model_scatter(
            metric_samples_single.reconstruction,
            metric_samples_potts.reconstruction,
            metric_name="Reconstruction Error",
            unit="/ Site",
            output_filename=output_dir / "scatter_models_recon_error_loglog.png",
            raw_read_counts_for_color=raw_counts,
            log_scale=True,
        )

        if diff_ais is not None and ais_single_vals is not None and ais_potts_vals is not None:
            plot_difference_histogram(
                diff_ais,
                metric_name="Negative Log-Likelihood (AIS)",
                unit="/ Site",
                output_filename=output_dir / "hist_diff_ais_log_likelihood.png",
            )
            plot_model_scatter(
                ais_single_vals,
                ais_potts_vals,
                metric_name="Negative Log-Likelihood (AIS)",
                unit="/ Site",
                output_filename=output_dir / "scatter_models_ais_log_likelihood_linear.png",
                raw_read_counts_for_color=raw_counts,
                log_scale=False,
            )
            plot_model_scatter(
                ais_single_vals,
                ais_potts_vals,
                metric_name="Negative Log-Likelihood (AIS)",
                unit="/ Site",
                output_filename=output_dir / "scatter_models_ais_log_likelihood_loglog.png",
                raw_read_counts_for_color=raw_counts,
                log_scale=True,
            )

        reporter.log("\n[INFO] Starting sequence generation and overlap analysis...")
        samples_single = sample_from_single_rbm(single_rbm, cfg.num_samples, cfg.burn_in, device)
        generated_single = [
            onehot_to_rna_seq(samples_single[i].cpu()) for i in range(samples_single.size(0))
        ]
        novel_single = [seq for seq in generated_single if seq not in train_seq_set]

        generated_potts: List[str] = []
        if num_betas > 0:
            samples_per_beta = cfg.num_samples // num_betas + (
                1 if cfg.num_samples % num_betas else 0
            )
            for beta_idx in range(num_betas):
                sample_tensor = sample_from_rbm(
                    potts_rbm, beta_idx, samples_per_beta, cfg.burn_in, device
                )
                generated_potts.extend(
                    onehot_to_rna_seq(sample_tensor[i].cpu()) for i in range(sample_tensor.size(0))
                )
        novel_potts = [
            seq for seq in generated_potts[: cfg.num_samples] if seq not in train_seq_set
        ]

        def _unique_stats(seq_list: Sequence[str]) -> Tuple[int, float, int]:
            if not seq_list:
                return 0, 0.0, 0
            unique = len(set(seq_list))
            total = len(seq_list)
            return unique, unique / total if total else 0.0, total

        unique_single, ratio_single, total_single = _unique_stats(novel_single)
        unique_potts, ratio_potts, total_potts = _unique_stats(novel_potts)
        reporter.log(
            "Uniqueness of Novel Generated Sequences (excluded from training set):\n"
            f"  single-β RBM: {unique_single} unique / {total_single} generated ({ratio_single:.3f})\n"
            f"  multi-β RBM:  {unique_potts} unique / {total_potts} generated ({ratio_potts:.3f})"
        )

        final_round_counter: Dict[str, float] = {}
        for idx in final_round_test_indices:
            onehot_vis, _, rc_val, _ = dataset.get_full_record(idx)
            if onehot_vis.dim() == 1:
                D_len_local = dataset.get_mode_length()
                Q_local = onehot_vis.numel() // D_len_local
                onehot_vis = onehot_vis.view(D_len_local, Q_local)
            seq = onehot_to_rna_seq(onehot_vis)
            final_round_counter[seq] = final_round_counter.get(seq, 0.0) + float(rc_val)

        reference_top_sequences = [
            seq
            for seq, _ in sorted(
                final_round_counter.items(), key=lambda item: item[1], reverse=True
            )[: cfg.overlap_max_n]
        ]
        counts_single = {seq: novel_single.count(seq) for seq in set(novel_single)}
        counts_potts = {seq: novel_potts.count(seq) for seq in set(novel_potts)}

        overlap_single = []
        overlap_potts = []
        n_values = list(range(1, cfg.overlap_max_n + 1))
        for n in n_values:
            ref_set = set(reference_top_sequences[:n])
            top_single = {
                seq
                for seq, _ in sorted(counts_single.items(), key=lambda item: item[1], reverse=True)[
                    :n
                ]
            }
            top_potts = {
                seq
                for seq, _ in sorted(counts_potts.items(), key=lambda item: item[1], reverse=True)[
                    :n
                ]
            }
            overlap_single.append(calculate_overlap_ratio(ref_set, top_single))
            overlap_potts.append(calculate_overlap_ratio(ref_set, top_potts))

        plot_overlap_curve(
            n_values,
            overlap_single,
            overlap_potts,
            output_path=output_dir / "overlap_at_N_novel.png",
        )

        reporter.log(f"[INFO] Evaluation summary written to {summary_path}")
        reporter.log("[INFO] Evaluation finished successfully.")
        reporter.flush()
        return EvaluationResult(output_dir=output_dir, summary_path=summary_path)
