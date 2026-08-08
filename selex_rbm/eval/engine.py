"""Evaluation engine orchestrating SELEX RBM checkpoint analysis."""

from __future__ import annotations

import random
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from selex_rbm.config import TrainingConfig, write_toml_config
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import StructuralFeatureStore
from selex_rbm.data.struct_metrics import compute_dot_bracket_metrics
from selex_rbm.models import (
    AugmentedVisibleLayout,
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    onehot_to_rna_seq,
    sample_from_rbm,
    sample_from_single_rbm,
)
from selex_rbm.serialization import load_tensor_payload
from selex_rbm.utils import pick_free_gpu
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetService

from .config import (
    EvalRunConfig,
    discover_single_checkpoint,
    extract_hidden_factor,
    serialise_eval_config,
)
from .metrics import (
    MetricSamples,
    calculate_overlap_ratio,
    compute_ais_log_likelihood_temperature_annealing,
    compute_beta_metrics,
    compute_single_metrics,
    weighted_mean,
)
from .reporting import EvalReporter
from .services import (
    aggregate_metric_samples,
    build_correlation_table,
    build_metric_table,
    compute_statistical_summary,
    dataset_read_count_threshold_sequences,
    dataset_top_n_sequences,
    load_split_artifacts,
    prepare_count_tensors,
)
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


def _format_threshold(value: float) -> str:
    return f"{value:g}"


def _evaluation_cohort_slug(cfg: EvalRunConfig) -> str:
    if cfg.read_count_threshold is not None:
        return f"rcGE{_format_threshold(cfg.read_count_threshold)}"
    return f"topN_{cfg.top_n}"


def _set_random_seed(seed: int, device: Optional[torch.device] = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


class EvaluationEngine:
    """Coordinate model evaluation based on :class:`EvalRunConfig`."""

    def __init__(self, config: EvalRunConfig) -> None:
        self.config = config

    def _prepare_struct_features(
        self, dataset: RnaSeqBetaDataset
    ) -> Tuple[
        Optional[StructuralFeatureStore], Optional[AugmentedVisibleLayout], Dict[str, object]
    ]:
        struct_cfg = self.config.struct_features
        if not struct_cfg.enabled:
            return None, None, {}

        training_cfg = TrainingConfig()
        training_cfg.runtime.struct_features = copy.deepcopy(struct_cfg)
        training_cfg.data.data_dir = str(self.config.data_dir)
        if self.config.split_json is not None:
            training_cfg.data.split_file = str(self.config.split_json)

        context = TrainingServicesContext(config=training_cfg, device=torch.device("cpu"))
        dataset_service = DatasetService(training_cfg)

        struct_store, _ = dataset_service._load_struct_features(context, dataset)
        if struct_store is None:
            raise RuntimeError(
                "Structural features were requested but no cached artefacts were found. "
                "Run the structural feature pipeline before evaluation."
            )

        metadata = dict(context.metadata)
        struct_meta = metadata.get("struct_feature_metadata", {}) or {}
        include_base = bool(
            struct_meta.get("include_base_one_hot", struct_cfg.include_base_one_hot)
        )
        layout = struct_store.get_layout()
        seq_meta = struct_meta.get("sequence_attrs", {}) or {}
        comp_dim = int(seq_meta.get("composition_dim", 0))
        cluster_dim = int(seq_meta.get("cluster_dim", 0))
        numeric_dim = int(seq_meta.get("numeric_dim", 0))
        if (
            layout.sequence_attr_dim
            and comp_dim + cluster_dim + numeric_dim < layout.sequence_attr_dim
        ):
            numeric_dim = layout.sequence_attr_dim - comp_dim - cluster_dim

        visible_layout = AugmentedVisibleLayout(
            sequence_length=layout.sequence_length,
            base_states=4,
            include_base=include_base,
            sequence_attr_composition_dim=comp_dim,
            sequence_attr_cluster_dim=cluster_dim,
            sequence_attr_numeric_dim=max(0, numeric_dim),
            msa_tokens=layout.msa_tokens,
            dot_tokens=layout.dot_bracket_tokens,
        )

        return struct_store, visible_layout, metadata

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
        cohort_slug = _evaluation_cohort_slug(cfg)
        default_output = checkpoint_dir / (
            f"eval_epoch_{cfg.epoch}_{cohort_slug}_samples_{cfg.num_samples}{suffix}"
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

    @torch.no_grad()
    def run(self) -> EvaluationResult:
        cfg = self._resolve_config()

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

        _set_random_seed(cfg.seed)
        reporter.log(f"[INFO] Random seeds set to {cfg.seed}.")

        dataset = RnaSeqBetaDataset(str(cfg.data_dir))
        struct_store: Optional[StructuralFeatureStore] = None
        visible_layout: Optional[AugmentedVisibleLayout] = None
        struct_metadata: Dict[str, object] = {}
        if cfg.struct_features.enabled:
            struct_store, visible_layout, struct_metadata = self._prepare_struct_features(dataset)

        D_len = dataset.get_mode_length()
        num_betas = dataset.get_num_betas()
        reporter.log(
            f"[INFO] Loaded dataset with {len(dataset)} samples; rounds={dataset.get_rounds_sorted()}"
        )
        if visible_layout is not None:
            enabled_blocks = struct_metadata.get(
                "struct_feature_enabled", list(cfg.struct_features.enabled)
            )
            reporter.log(
                f"[INFO] Struct features enabled: blocks={enabled_blocks}, include_base={visible_layout.include_base}, "
                f"msa_tokens={visible_layout.msa_tokens}"
            )
            manifest_path = struct_metadata.get("struct_feature_manifest")
            if manifest_path:
                reporter.log(f"[INFO] Struct feature manifest: {manifest_path}")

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

        single_rbm = SingleTemperatureRBM(D_len, 4, H_E_units).to(device)
        ckpt_payload = load_tensor_payload(single_ckpt_path, map_location=device)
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

        if visible_layout is not None:
            potts_rbm = MultiTemperatureRBM(
                D_len,
                4,
                H_E_units,
                num_betas,
                H_G_units,
                visible_layout=visible_layout,
            ).to(device)
        else:
            potts_rbm = MultiTemperatureRBM(D_len, 4, H_E_units, num_betas, H_G_units).to(device)
        potts_state = load_tensor_payload(
            Path(cfg.checkpoint_dir) / f"checkpoint_epoch_{cfg.epoch}.pth",
            map_location=device,
        )
        try:
            potts_rbm.load_state_dict(potts_state["model_state_dict"])
        except RuntimeError as exc:
            raise RuntimeError(
                "Failed to load multi-β checkpoint; verify structural feature layout matches training."
            ) from exc
        potts_rbm.eval()
        reporter.log(f"[INFO] Loaded multi-β RBM epoch {cfg.epoch}")

        split_artifacts = load_split_artifacts(dataset, Path(cfg.split_json))
        train_indices = split_artifacts.train_indices
        test_indices = split_artifacts.test_indices
        train_seq_set = split_artifacts.train_sequences
        reporter.log(
            f"[INFO] Loaded split indices: train={len(train_indices)}, test={len(test_indices)}"
        )

        final_round_test_indices = [
            idx for idx in test_indices if dataset.get_full_record(idx)[1] == num_betas - 1
        ]
        if not final_round_test_indices:
            raise RuntimeError("No test data found for final round.")

        if cfg.read_count_threshold is not None:
            evaluation_tuples = dataset_read_count_threshold_sequences(
                dataset,
                final_round_test_indices,
                cfg.read_count_threshold,
                frequency_already_log=freq_already_log,
            )
            cohort_description = (
                "Final-round fixed-test sequences with read count >= "
                f"{_format_threshold(cfg.read_count_threshold)} (n={len(evaluation_tuples)})"
            )
        else:
            evaluation_tuples = dataset_top_n_sequences(
                dataset, final_round_test_indices, cfg.top_n
            )
            cohort_description = f"Top-{cfg.top_n} Sequences"
        if not evaluation_tuples:
            raise RuntimeError(f"No sequences available for cohort: {cohort_description}.")
        reporter.log(f"[INFO] Evaluation cohort: {cohort_description}")

        evaluation_indices = [t[0] for t in evaluation_tuples]
        evaluation_seq_ids = [int(dataset.get_full_record(idx)[3]) for idx in evaluation_indices]
        dot_metrics_top = None
        if struct_store is not None:
            dot_metrics_top = compute_dot_bracket_metrics(
                struct_store,
                sequence_ids=evaluation_seq_ids,
            )
        rc_weights = np.array([t[2] for t in evaluation_tuples], dtype=np.float64)
        counts_bundle = prepare_count_tensors(
            dataset=dataset,
            indices=evaluation_indices,
            device=device,
            round_count=num_betas,
            struct_store=struct_store,
            include_base_one_hot=visible_layout.include_base if visible_layout else True,
        )
        base_batch = counts_bundle.onehot
        v_augmented = counts_bundle.augmented if counts_bundle.augmented is not None else base_batch
        b_batch = counts_bundle.beta_indices

        if cfg.reset_rng_per_model:
            _set_random_seed(cfg.seed, device)
        recon_single, pseudo_single = compute_single_metrics(single_rbm, base_batch)
        if cfg.reset_rng_per_model:
            _set_random_seed(cfg.seed, device)
        recon_potts, pseudo_potts = compute_beta_metrics(
            potts_rbm,
            v_augmented,
            b_batch,
            reduction="none",
        )

        ais_neg_single = ais_neg_potts = None
        ais_sem_single = ais_sem_potts = np.nan
        ais_neg_single_weighted = ais_neg_potts_weighted = np.nan
        can_compute_ais = cfg.compute_ais and (
            visible_layout is None or visible_layout.total_dim == D_len * 4
        )
        if can_compute_ais:
            if cfg.reset_rng_per_model:
                _set_random_seed(cfg.seed, device)
            ais_tensor_single, sem_single = compute_ais_log_likelihood_temperature_annealing(
                single_rbm,
                base_batch,
                None,
                cfg.ais_chains,
                cfg.ais_intermediates,
                cfg.ais_gibbs_steps,
                cfg.ais_alpha,
                device,
                log_fn=reporter.log,
            )
            if cfg.reset_rng_per_model:
                _set_random_seed(cfg.seed, device)
            ais_tensor_potts, sem_potts = compute_ais_log_likelihood_temperature_annealing(
                potts_rbm,
                v_augmented,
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
            # NOTE: `compute_ais_log_likelihood_temperature_annealing` returns
            # SEM(log Z). Since we report AIS metrics as NLL/nt, we convert the
            # SEM accordingly.
            ais_sem_single = float(sem_single.cpu().item()) / D_len
            ais_sem_potts = float(sem_potts.cpu().item()) / D_len
            ais_neg_single_weighted = weighted_mean(ais_neg_single, rc_weights)
            ais_neg_potts_weighted = weighted_mean(ais_neg_potts, rc_weights)
        elif cfg.compute_ais:
            reporter.log(
                "[WARN] Skipping AIS computation: augmented visible layout currently unsupported."
            )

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

        agg_single = aggregate_metric_samples(
            metric_samples_single,
            rc_weights,
            ais_weighted_value=(
                ais_neg_single_weighted
                if metric_samples_single.ais_neg_loglik is not None
                else None
            ),
        ).metrics
        agg_potts = aggregate_metric_samples(
            metric_samples_potts,
            rc_weights,
            ais_weighted_value=(
                ais_neg_potts_weighted if metric_samples_potts.ais_neg_loglik is not None else None
            ),
        ).metrics

        metric_table = build_metric_table(
            top_n=len(evaluation_tuples),
            single=agg_single,
            potts=agg_potts,
            ais_sem_single=ais_sem_single,
            ais_sem_potts=ais_sem_potts,
            cohort_label=cohort_description,
        )
        reporter.log("")
        reporter.log_table(metric_table.title, metric_table.headers, metric_table.rows)

        correlation_table = build_correlation_table(
            rc_weights=rc_weights,
            metrics_single=metric_samples_single,
            metrics_potts=metric_samples_potts,
            freq_already_log=freq_already_log,
        )
        reporter.log_table(
            correlation_table.title,
            correlation_table.headers,
            correlation_table.rows,
        )

        if dot_metrics_top is not None:
            annotated = cast(int, dot_metrics_top["annotated"])
            total = cast(int, dot_metrics_top["total"])
            match_ratio = cast(float, dot_metrics_top["match_ratio"])
            reporter.log(
                "[INFO] Dot-bracket consistency (%s): matched=%d/%d (%.4f)"
                % (
                    cohort_description,
                    annotated,
                    total,
                    match_ratio,
                )
            )
            if dot_metrics_top["coverage_samples"]:
                coverage_mean = cast(float, dot_metrics_top["coverage_mean"])
                coverage_std = cast(float, dot_metrics_top["coverage_std"])
                reporter.log(
                    "[INFO] Dot-bracket coverage (annotated %s): mean=%.4f, std=%.4f"
                    % (
                        cohort_description,
                        coverage_mean,
                        coverage_std,
                    )
                )
            else:
                reporter.log(
                    "[INFO] Dot-bracket coverage (annotated %s): no dot-bracket records available"
                    % cohort_description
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
        ais_single_vals = metric_samples_single.ais_neg_loglik
        ais_potts_vals = metric_samples_potts.ais_neg_loglik

        stats_summary = compute_statistical_summary(
            diff_re=diff_re,
            diff_pl=diff_pl,
            diff_ais=diff_ais,
            samples_single=metric_samples_single,
            samples_potts=metric_samples_potts,
            rc_weights=rc_weights,
            include_weighted=cfg.weighted_stats,
        )

        reporter.log("")
        reporter.log("=== Shapiro-Wilk Test for Normality of Differences (Multi-β - Single-β) ===")
        for line in stats_summary.shapiro_lines:
            reporter.log(line)

        reporter.log("")
        reporter.log("=== Recommended Statistical Test ===")
        for line in stats_summary.recommendations:
            reporter.log(line)

        def _log_table(title: str, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
            if isinstance(rows, Sequence) and rows:
                reporter.log_table(title, headers, rows)

        if cfg.unweighted_stats:
            _log_table(
                "Paired t-test (Unweighted)",
                ["Metric", "t", "p-value", "Cohen's d", "Magnitude"],
                stats_summary.unweighted_t_rows,
            )
            _log_table(
                "Wilcoxon signed-rank (Unweighted)",
                ["Metric", "W", "p-value", "Rank-biserial", "Magnitude"],
                stats_summary.unweighted_w_rows,
            )

        if cfg.weighted_stats:
            _log_table(
                "Weighted Paired t-test",
                ["Metric", "t", "p-value", "Cohen's d", "Magnitude"],
                stats_summary.weighted_t_rows,
            )
            _log_table(
                "Weighted Wilcoxon signed-rank",
                ["Metric", "z", "p-value", "Rank-biserial", "Magnitude"],
                stats_summary.weighted_w_rows,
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
