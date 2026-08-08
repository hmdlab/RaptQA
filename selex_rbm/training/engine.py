"""End-to-end orchestration for the public SELEX RBM training command."""

from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, cast

import matplotlib

# Force headless rendering (the engine often runs inside GPU-enabled servers).
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from selex_rbm.config import (
    TrainingConfig,
)
from selex_rbm.data import (
    RnaSeqBetaDataset,
)
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    compute_loss,
    compute_pseudo_likelihood_incr_single,
    reconstruction_error,
    reconstruction_error_single,
    single_beta_cd_loss,
)
from selex_rbm.models import AugmentedVisibleLayout
from selex_rbm.serialization import load_tensor_payload
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.checkpointing import CheckpointManager
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.metadata import persist_run_metadata
from selex_rbm.training.metrics import (
    BatchTuple,
    compute_activation_sparsity_loss,
    compute_beta_metrics,
    compute_free_energy_for_loader_by_beta_subset,
    compute_free_energy_for_loader_singleRBM,
    compute_free_energy_for_random_data_by_beta,
    compute_free_energy_for_random_data_singleRBM,
    compute_round_wise_recon_and_pl,
    compute_timing_memory,
)
from selex_rbm.training.output import derive_result_directory
from selex_rbm.training.plots import (
    plot_beta_history,
    plot_distribution_metrics_history,
    plot_free_energy_histogram_by_beta,
    plot_free_energy_histogram_singleBeta,
    plot_marginal_distribution_comparison_by_round,
    plot_rbm_params_stats,
    plot_round_wise_metrics_history,
    plot_training_history,
)
from selex_rbm.training.reporting import (
    print_distribution_comparison,
    print_distribution_comparison_singleBeta,
)
from selex_rbm.training.sampling import create_weighted_subset_loader
from selex_rbm.training.services import (
    DatasetService,
    TrainingServicesContext,
    run_trainer_with_services,
)
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    FallbackPolicy,
    VRAMGuardConfig,
    VRAMResourceGuard,
)
from selex_rbm.training.services.sampler import SamplerService
from selex_rbm.utils import (
    format_bytes,
    init_seed,
    log_cuda_memory,
    memory_debug_enabled,
    normalise_device,
    pick_free_gpu,
    tensor_nbytes,
)

DEFAULT_VRAM_GUARD = VRAMGuardConfig(
    threshold_mib=4096,
    soft_margin_mib=2048,
    retry=2,
    fallback="cpu",
)


class Trainer:
    """High level coordinator for the SELEX RBM training workflow."""

    def __init__(self, config: Optional[TrainingConfig] = None) -> None:
        self.config = resolve_training_config(config)

    def _should_use_services(self) -> bool:
        """Return True when the modular trainer path should be used."""

        runtime_flag = bool(getattr(self.config.runtime, "use_trainer_services", False))
        env_value = os.getenv("SELEX_RBM_TRAINER_SERVICES")
        if env_value is not None:
            normalized = env_value.strip().lower()
            if normalized in {"", "0", "false", "no", "off"}:
                return False
            return True
        return runtime_flag

    def run(self) -> None:
        """Execute the end-to-end training routine."""

        if self._should_use_services():
            run_trainer_with_services(self.config)
            return

        # Training proceeds through the following stages:
        #   1. Resolve runtime/device/data configuration and initialise RNG.
        #   2. Materialise dataset + train/test split and staging DataLoaders.
        #   3. Build weighted samplers / lookup tensors used by both pretrain and
        #      main training loops (incl. GPU caches when requested).
        #   4. Optionally perform the SingleTemperature (`G`) and MultiTemperature (`E`) pretrain
        #      phases, logging diagnostics and persisting intermediate artefacts.
        #   5. Run the main MultiTemperatureRBM training loop with periodic "light"
        #      (cheap) and "heavy" (expensive) evaluation passes.
        #   6. Persist checkpoints, plots, tables, and console summaries for each
        #      milestone for downstream analysis.
        self._run_legacy()

    def _run_legacy(self) -> Optional[Dict[str, Any]]:
        cfg = self.config
        runtime_cfg = cfg.runtime
        pre_cfg = cfg.pretrain
        main_cfg = cfg.main

        init_seed(runtime_cfg.seed)

        requested_device = runtime_cfg.device
        device_str = requested_device or pick_free_gpu()
        device_str, remapped_from = normalise_device(device_str)
        if remapped_from is not None:
            print(
                "[WARN] Requested device '",
                remapped_from,
                "' not visible; remapped to '",
                device_str,
                "'.",
                sep="",
            )
        runtime_cfg.device = device_str
        device = torch.device(device_str)
        print(f"[INFO] device={device}")
        # Ensure gradients are enabled even if a prior eval run disabled them.
        torch.set_grad_enabled(True)

        epochs_pre_E = pre_cfg.epochs_E
        epochs_pre_G = pre_cfg.epochs_G
        cd_k_pre = pre_cfg.cd_k
        N_top_pretrain = pre_cfg.top_k
        lr_preE = pre_cfg.lr_E
        lr_preG = pre_cfg.lr_G
        pretrain_E = pre_cfg.enable_E
        pretrain_G = pre_cfg.enable_G
        hidden_units_factor_E = pre_cfg.hidden_factor_E
        hidden_units_factor_G = pre_cfg.hidden_factor_G
        samples_for_pretrain = pre_cfg.samples
        light_interval_preE = pre_cfg.light_interval
        heavy_interval_preE = pre_cfg.heavy_interval
        light_interval_preG = pre_cfg.light_interval
        heavy_interval_preG = pre_cfg.heavy_interval
        load_pretrain_E_from = pre_cfg.load_E_from
        load_pretrain_G_from = pre_cfg.load_G_from

        should_train_preG = pretrain_G and load_pretrain_G_from is None and epochs_pre_G > 0
        should_train_preE = pretrain_E and load_pretrain_E_from is None and epochs_pre_E > 0

        epochs_main = main_cfg.epochs
        cd_steps_main = main_cfg.cd_steps
        lr_main = main_cfg.lr_main
        lr_beta = main_cfg.lr_beta if main_cfg.lr_beta is not None else lr_main
        use_pcd = main_cfg.use_pcd
        l1_square_lambda = main_cfg.l1_square_lambda
        beta_reg_lambda = main_cfg.beta_reg_lambda
        l1_lambda = main_cfg.l1_lambda
        activation_sparsity_lambda = main_cfg.activation_sparsity_lambda
        target_active_units = main_cfg.target_active_units
        diversity_lambda = main_cfg.diversity_lambda
        use_non_negative = main_cfg.use_non_negative
        batch_size = main_cfg.batch_size
        light_interval_main = main_cfg.light_interval
        heavy_interval_main = main_cfg.heavy_interval
        enable_heavy_logging = main_cfg.enable_heavy_logging
        samples_per_round_main = main_cfg.samples_per_round
        samples_for_distribution_main = main_cfg.samples_for_distribution
        pct_start = main_cfg.pct_start
        div_factor = main_cfg.div_factor
        final_div_factor = main_cfg.final_div_factor
        three_phase = main_cfg.three_phase
        weight_decay = main_cfg.weight_decay
        adam_betas = (main_cfg.adam_beta1, main_cfg.adam_beta2)
        cycle_momentum = main_cfg.cycle_momentum
        base_momentum = main_cfg.base_momentum
        max_momentum = main_cfg.max_momentum
        use_gpu_sampling = main_cfg.use_gpu_sampling

        freeze_g = main_cfg.freeze_g

        resume = runtime_cfg.resume

        # -----------------------------------
        # 2) Dataset materialisation
        # -----------------------------------
        services_context = TrainingServicesContext(
            config=self.config,
            device=device,
        )

        dataset_service = DatasetService(self.config)
        dataset_ctx = dataset_service.build(services_context)
        dataset = dataset_ctx.dataset
        D = dataset_ctx.D
        Q = dataset_ctx.Q
        num_betas = dataset_ctx.num_betas
        round_list = list(dataset_ctx.round_list)
        train_indices = dataset_ctx.train_indices
        test_indices = dataset_ctx.test_indices
        train_seqs = dataset_ctx.train_sequences
        test_seqs = dataset_ctx.test_sequences

        feature_layout = dataset_ctx.feature_layout
        struct_store = dataset_ctx.struct_features
        visible_cpu_cache: Optional[torch.Tensor] = None
        struct_feature_meta = dataset_ctx.struct_feature_metadata or {}
        seq_meta = cast(
            Dict[str, Any],
            struct_feature_meta.get("sequence_attrs", {}) if struct_feature_meta else {},
        )
        comp_dim = int(seq_meta.get("composition_dim", 0))
        cluster_dim = int(seq_meta.get("cluster_dim", 0))
        numeric_dim = int(seq_meta.get("numeric_dim", 0))
        include_base = bool(struct_feature_meta.get("include_base_one_hot", True))
        base_dim = (
            feature_layout.base_dim
            if feature_layout is not None
            else (D * Q if include_base else 0)
        )

        if feature_layout is not None:
            if feature_layout.per_base_states:
                raise NotImplementedError("RBM training does not support per-base feature blocks")
            if (
                feature_layout.sequence_attr_dim
                and comp_dim + cluster_dim + numeric_dim < feature_layout.sequence_attr_dim
            ):
                numeric_dim = feature_layout.sequence_attr_dim - comp_dim - cluster_dim
            visible_layout = AugmentedVisibleLayout(
                sequence_length=D,
                base_states=Q,
                include_base=include_base,
                sequence_attr_composition_dim=comp_dim,
                sequence_attr_cluster_dim=cluster_dim,
                sequence_attr_numeric_dim=max(0, numeric_dim),
                msa_tokens=feature_layout.msa_tokens,
                dot_tokens=feature_layout.dot_bracket_tokens,
            )
            if struct_store is not None and feature_layout.total_dim != base_dim:
                base_dataset = cast(Any, dataset._base if hasattr(dataset, "_base") else dataset)
                base_matrix = base_dataset.onehot_cpu
                data_rows = getattr(base_dataset, "data_list", None)
                if data_rows is None:
                    raise ValueError(
                        "Base dataset missing data_list for structural feature stitching"
                    )
                total_rows = base_matrix.size(0)
                visible_cpu_cache = torch.empty(
                    (total_rows, feature_layout.total_dim),
                    dtype=base_matrix.dtype,
                )
                for idx_row, entry in enumerate(data_rows):
                    seq_id = int(entry[0])
                    base_vector = (
                        base_matrix[idx_row]
                        if feature_layout.base_dim
                        else base_matrix[idx_row].new_empty((0,), dtype=base_matrix.dtype)
                    )
                    visible_cpu_cache[idx_row] = struct_store.concat_visible(seq_id, base_vector)
        else:
            visible_layout = AugmentedVisibleLayout.base_only(D, Q)
            base_dataset = cast(Any, dataset._base if hasattr(dataset, "_base") else dataset)
            visible_cpu_cache = base_dataset.onehot_cpu

        supports_pseudo_likelihood = visible_layout.base_dim > 0

        if visible_cpu_cache is None:
            base_dataset = cast(Any, dataset._base if hasattr(dataset, "_base") else dataset)
            visible_cpu_cache = base_dataset.onehot_cpu

        sampler_service = SamplerService(self.config)
        sampler_ctx = sampler_service.prepare(services_context, dataset_ctx)
        sampling = sampler_ctx.sampling_resources
        use_gpu_sampling = sampler_ctx.use_gpu_sampling
        train_loader = sampler_ctx.train_loader
        test_loader = sampler_ctx.test_loader
        train_loader_eval = sampler_ctx.train_eval_loader
        test_loader_eval = sampler_ctx.test_eval_loader
        train_weights = sampler_ctx.train_weights
        test_weights = sampler_ctx.test_weights
        gpu_sampling = sampler_ctx.gpu_sampling
        all_onehot = sampler_ctx.all_onehot
        all_bidx = sampler_ctx.all_bidx
        train_idx_tensor = sampler_ctx.train_idx_tensor
        test_idx_tensor = sampler_ctx.test_idx_tensor
        subset_recycling = sampler_ctx.subset_recycling
        ds_train = sampling.train_subset
        ds_test = sampling.test_subset

        # If structural features are present, replace the base one-hot caches used by
        # the GPU sampling path with the augmented visible matrix so the training
        # loop consumes the correct dimensionality (sequence attrs/MSA).
        if (
            use_gpu_sampling
            and gpu_sampling is not None
            and visible_cpu_cache is not None
            and visible_cpu_cache.numel() > 0
            and visible_cpu_cache.size(1) != base_dim
        ):
            # Replace GPU sampling caches with the augmented visible matrix
            # (base one-hot concatenated with structural features). This keeps
            # all downstream evaluation paths (recon/PL, FE hist) consistent
            # with the model's visible layout and prevents shape mismatches
            # when dot-bracket/MSA blocks are enabled.
            aug_gpu = visible_cpu_cache.to(device, non_blocking=True)
            gpu_sampling.all_onehot = aug_gpu
            # Drop subset caches so they are rematerialised from the augmented tensor
            gpu_sampling.train_onehot = None
            gpu_sampling.test_onehot = None
            all_onehot = aug_gpu

        def _extract_visible_and_beta(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
            """Normalise batched samples to (visible, beta_idx).

            Legacy loaders yielded `(visible, beta)` while FeatureAwareDataset returns
            `(visible, beta, read_count, seq_id)`. This helper keeps the legacy
            training loop agnostic to the underlying tuple width.
            """

            if isinstance(batch, (list, tuple)):
                if len(batch) >= 2:
                    return batch[0], batch[1]
            raise ValueError("Unexpected batch format; expected at least (visible, beta_index).")

        # -----------------------------
        # 3) Round-wise read-count totals (train / test)
        # -----------------------------
        round_weight_train = [0.0] * num_betas
        round_weight_test = [0.0] * num_betas
        for idx in train_indices:
            _, b_, rc, _ = dataset.get_full_record(idx)
            round_weight_train[b_] += rc
        for idx in test_indices:
            _, b_, rc, _ = dataset.get_full_record(idx)
            round_weight_test[b_] += rc

        # Round-by-round read-count tensor for the entire dataset.
        # Materialise the round × sequence count tensor once; downstream metric
        # code expects the GPU representation for efficient slicing. The VRAM
        # guard automatically chunks or falls back to CPU when necessary.
        log_cuda_memory("trainer:before_counts_map", device)
        runtime_guard_cfg = runtime_cfg.vram_guard
        guard_cfg = DEFAULT_VRAM_GUARD
        if runtime_guard_cfg:
            guard_cfg = VRAMGuardConfig(
                threshold_mib=int(runtime_guard_cfg.threshold_mib),
                soft_margin_mib=int(runtime_guard_cfg.soft_margin_mib),
                retry=int(runtime_guard_cfg.retry),
                fallback=cast(FallbackPolicy, str(runtime_guard_cfg.fallback)),
                chunk_candidates=(
                    tuple(runtime_guard_cfg.chunk_candidates)
                    if runtime_guard_cfg.chunk_candidates
                    else None
                ),
            )
        vram_guard = VRAMResourceGuard(guard_cfg, device)
        counts_builder = ChunkedCountsBuilder(dataset, round_list, device)
        total_sequences = len(dataset)
        bytes_per_value = 4  # float32
        counts_bytes = len(round_list) * dataset.num_seqs * bytes_per_value
        index_bytes = max(total_sequences, 1) * bytes_per_value
        margin_bytes = max(int((counts_bytes + index_bytes) * 0.1), 64 * 1024 * 1024)
        requested_mib = max(
            128,
            math.ceil((counts_bytes + index_bytes + margin_bytes) / (1024 * 1024)),
        )
        chunk_candidates = (
            list(guard_cfg.chunk_candidates)
            if guard_cfg.chunk_candidates
            else [max(1, total_sequences // 4 or 1)]
        )
        decision = vram_guard.evaluate(
            requested_mib=requested_mib,
            chunk_candidates=chunk_candidates,
            metadata={"stage": "trainer_counts_global"},
        )
        if decision.status in {"chunked", "cpu"}:
            print(
                "[WARN] VRAM guard activated for dataset counts: "
                f"{decision.reason}; {decision.as_log_message()}"
            )
        counts_bundle = counts_builder.build(list(range(total_sequences)), decision)
        data_counts_map_all = counts_bundle.counts
        if memory_debug_enabled():
            extra = f"data_counts_map_all={format_bytes(tensor_nbytes(data_counts_map_all))}"
            log_cuda_memory("trainer:counts_map_all", device, extra=extra)

        # Initialise train/test count maps (same shape as the global map).
        M_all = dataset.num_seqs
        # The following tensors track read-count distributions for the
        # train/test subsets separately; the shape matches `data_counts_map_all`
        # so callers can freely compare them without additional reshaping.
        train_data_counts_map = torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
        test_data_counts_map = torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
        if memory_debug_enabled():
            extra = (
                f"train_data_counts_map={format_bytes(tensor_nbytes(train_data_counts_map))}, "
                f"test_data_counts_map={format_bytes(tensor_nbytes(test_data_counts_map))}"
            )
            log_cuda_memory("trainer:counts_map_train_test", device, extra=extra)
        for i in train_indices:
            _, bidx, rc, seq_id = dataset.get_full_record(i)
            train_data_counts_map[bidx, seq_id] += rc
        for i in test_indices:
            _, bidx, rc, seq_id = dataset.get_full_record(i)
            test_data_counts_map[bidx, seq_id] += rc

        # -----------------------------
        # 4) Build SingleTemperatureRBM pretrain subsets (final & first round views)
        # -----------------------------
        # Cache indexes for the first/last round — reused by both E/G pretrain.
        r_final = max(round_list)
        idx_final = dataset.round_to_idx[r_final]
        r_first = min(round_list)
        idx_first = dataset.round_to_idx[r_first]

        if pretrain_E:

            # --- (A) Collect top-N training sequences from the final round ---
            # These drive the SingleBeta pretrain "E" phase. We fall back to all
            # final-round sequences if the split removed every training sample
            # (can happen with extremely small toy datasets).
            final_train_records: List[Tuple[int, float]] = []
            for i in range(len(dataset)):
                _, b_, rc, seq_id = dataset.get_full_record(i)
                if b_ == idx_final and dataset.id_to_seq[seq_id] in train_seqs:
                    final_train_records.append((seq_id, rc))
            if not final_train_records:
                print(
                    "[WARN] No training sequences found in the final round; "
                    "falling back to all final-round sequences for pretraining."
                )
                for i in range(len(dataset)):
                    _, b_, rc, seq_id = dataset.get_full_record(i)
                    if b_ == idx_final:
                        final_train_records.append((seq_id, rc))
            final_train_records.sort(key=lambda x: x[1], reverse=True)
            N_top_E = min(len(final_train_records), N_top_pretrain)
            final_top_train_ids = [sid for sid, _ in final_train_records[:N_top_E]]
            final_top_indices_train = [
                i
                for i in range(len(dataset))
                if (
                    dataset.get_full_record(i)[1] == idx_final
                    and dataset.get_full_record(i)[3] in final_top_train_ids
                )
            ]

            loader_final_top_train_E = create_weighted_subset_loader(
                dataset,
                final_top_indices_train,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
            )

            # --- (B) Mirror the selection for the test split so diagnostics can
            # compare train/test behaviour using the same number of sequences.
            final_test_records: List[Tuple[int, float]] = []
            for i in range(len(dataset)):
                _, b_, rc, seq_id = dataset.get_full_record(i)
                if b_ == idx_final and dataset.id_to_seq[seq_id] in test_seqs:
                    final_test_records.append((seq_id, rc))
            if not final_test_records:
                print(
                    "[WARN] No test sequences found in the final round; "
                    "reusing top training sequences for evaluation metrics."
                )
                final_test_records = final_train_records[:N_top_E]
            final_test_records.sort(key=lambda x: x[1], reverse=True)
            N_top_test_E = min(len(final_test_records), N_top_pretrain)
            final_top_test_ids = {sid for sid, _ in final_test_records[:N_top_test_E]}

            final_top_indices_test = [
                i
                for i in range(len(dataset))
                if (
                    dataset.get_full_record(i)[1] == idx_final
                    and dataset.get_full_record(i)[3] in final_top_test_ids
                )
            ]

            loader_final_top_test_E = create_weighted_subset_loader(
                dataset,
                final_top_indices_test,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
            )

        # --- (C) Gather first-round top sequences for `G` pretrain ---
        if pretrain_G:
            # First-round sequences drive the `G` pretrain pass (which learns the
            # shared Gibbs sampler state). Selection mirrors the final-round flow
            # above but works off the earliest round.
            first_train_records: List[Tuple[int, float]] = []
            for i in range(len(dataset)):
                _, b_, rc, seq_id = dataset.get_full_record(i)
                if b_ == idx_first and dataset.id_to_seq[seq_id] in train_seqs:
                    first_train_records.append((seq_id, rc))
            first_train_records.sort(key=lambda x: x[1], reverse=True)
            N_top_G = min(len(first_train_records), N_top_pretrain)
            first_top_train_ids = [sid for sid, _ in first_train_records[:N_top_G]]
            first_top_indices_train = [
                i
                for i in train_indices
                if (
                    dataset.get_full_record(i)[1] == idx_first  # belongs to first round
                    and dataset.get_full_record(i)[3] in first_top_train_ids
                )
            ]

            loader_first_top_train_G = create_weighted_subset_loader(
                dataset,
                first_top_indices_train,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
            )

            # --- (D) Repeat the selection for the test split ---
            first_test_records: List[Tuple[int, float]] = []
            for i in range(len(dataset)):
                _, b_, rc, seq_id = dataset.get_full_record(i)
                if b_ == idx_first and dataset.id_to_seq[seq_id] in test_seqs:
                    first_test_records.append((seq_id, rc))
            first_test_records.sort(key=lambda x: x[1], reverse=True)
            N_top_test_G = min(len(first_test_records), N_top_pretrain)
            first_top_test_ids = [sid for sid, _ in first_test_records[:N_top_test_G]]
            first_top_indices_test = [
                i
                for i in test_indices
                if (
                    dataset.get_full_record(i)[1] == idx_first
                    and dataset.get_full_record(i)[3] in first_top_test_ids
                )
            ]

            loader_first_top_test_G = create_weighted_subset_loader(
                dataset,
                first_top_indices_test,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
            )

        # -----------------------------
        # 4-B. SingleTemperatureRBM pretrain evaluation helper
        # -----------------------------
        def pretrain_evaluation_singleRBM(
            rbm: SingleTemperatureRBM,
            epoch: int,
            train_loader_full: DataLoader[Any],
            test_loader_full: DataLoader[Any],
            train_data_counts_map: torch.Tensor,
            test_data_counts_map: torch.Tensor,
            round_list: List[int],
            data_counts_map_all: torch.Tensor,
            dataset: RnaSeqBetaDataset,
            out_dir: Path,
            device: torch.device,
            top_n: int = 100,
            num_samples: int = 1000,
            flag_E_or_G: str = "E",
            train_seqs: Set[str] = set(),
            test_seqs: Set[str] = set(),
        ) -> List[Dict[str, float]]:
            """Run the expensive SingleTemperatureRBM diagnostics for the pretrain pass.

            Outputs include:
              1. Free-energy histograms (train / test / random baselines).
              2. Top-N motif frequency comparisons for the targeted round
                 (final round for "E", first round for "G").
              3. Text summaries mirroring the legacy distribution comparison
                 helpers, written to disk for side-by-side evaluation.
            """
            out_dir.mkdir(parents=True, exist_ok=True)

            # Free-energy histograms for train/test/random baselines.
            train_energies = compute_free_energy_for_loader_singleRBM(
                rbm, train_loader_full, device=device, max_samples=1000
            )
            test_energies = compute_free_energy_for_loader_singleRBM(
                rbm, test_loader_full, device=device, max_samples=1000
            )
            rand_energies = compute_free_energy_for_random_data_singleRBM(
                rbm, D=rbm.D, Q=rbm.Q, device=device, num_samples=1000
            )
            plot_free_energy_histogram_singleBeta(
                train_energies=train_energies,
                test_energies=test_energies,
                rand_energies=rand_energies,
                epoch=epoch,
                out_dir=str(out_dir),
                bins=50,
            )

            # 1) Select the round we will compare (final for E / first for G).
            rounds = [r_final if flag_E_or_G == "E" else r_first]

            # 2) Convert the tensor-based count maps into dictionaries for the
            #    legacy reporting helpers.
            def tensor_to_dict(t: torch.Tensor) -> Dict[str, float]:
                return {
                    seq: float(t[idx].item())
                    for idx, seq in enumerate(dataset.id_to_seq)
                    if t[idx].item() > 0
                }

            data_dicts = [tensor_to_dict(data_counts_map_all[dataset.round_to_idx[rounds[0]]])]
            train_dicts = [tensor_to_dict(train_data_counts_map[dataset.round_to_idx[rounds[0]]])]
            test_dicts = [tensor_to_dict(test_data_counts_map[dataset.round_to_idx[rounds[0]]])]

            # 3) Define target artefact paths (mirrors the legacy naming).
            suffix = "E" if flag_E_or_G == "E" else "G"
            out_txt = Path(out_dir) / f"single_distribution_comparison_{suffix}_epoch_{epoch}.txt"

            # 4) Run the reporting helper and capture metrics for logging.
            metrics: List[Dict[str, float]] = print_distribution_comparison_singleBeta(
                rbm=rbm,
                round_list=rounds,
                data_counts_map=data_dicts,
                train_data_counts_map=train_dicts,
                test_data_counts_map=test_dicts,
                output_file=str(out_txt),
                samples_per_round=num_samples,
                device=device,
                top_n=top_n,
                epoch=epoch,
                id_to_seq=dataset.id_to_seq,
            )
            return metrics

        # ---------------------------------------------------------------
        # 5) Establish output directory and supporting managers
        # ---------------------------------------------------------------
        # Derive the legacy-compatible directory name (many downstream scripts
        # rely on the exact format). The string intentionally mirrors the
        # historical naming scheme so that regression comparisons remain valid.
        output_dir = derive_result_directory(cfg)
        artifact_mgr = ArtifactManager.from_path(output_dir)
        # Persist a snapshot of the resolved configuration so we can
        # reconstruct exact runs even if the CLI inputs were partially derived
        # from defaults.
        persist_run_metadata(artifact_mgr.base_dir, cfg, device_str)
        checkpoint_mgr = CheckpointManager(artifact_mgr.base_dir)
        experiment_logger = ExperimentLogger(artifact_mgr.base_dir)

        # -----------------------------
        # 5) Run SingleTemperatureRBM pretraining (G/E)
        # -----------------------------
        if pretrain_G:
            single_rbm_G = SingleTemperatureRBM(
                D,
                Q,
                int(D * hidden_units_factor_G),
                l1_square_lambda=l1_square_lambda,
                l1_lambda=l1_lambda,
            ).to(device)
            optimizer_pre_G = optim.AdamW(single_rbm_G.parameters(), lr=lr_preG)

        def compute_single_rbm_metrics(
            rbm: SingleTemperatureRBM,
            loader_subset: DataLoader[Any],
            device: torch.device,
            cd_k: int = 1,
        ) -> Tuple[float, float, float]:
            """Return average CD loss / reconstruction error / pseudo-likelihood."""
            rbm.eval()
            sum_loss_ = 0.0
            sum_recon_ = 0.0
            sum_pl_ = 0.0
            cnt_ = 0
            with torch.no_grad():
                for v_batch, _, _, _ in loader_subset:
                    B_ = v_batch.size(0)
                    cnt_ += B_
                    v_batch = v_batch.to(device)
                    # loss_val_ = single_beta_cd_loss(rbm, v_batch, cd_k=cd_k)
                    # sum_loss_ += loss_val_.item() * B_
                    # r_err = reconstruction_error_single(rbm, v_batch)
                    # sum_recon_ += r_err * B_
                    # pl_val = compute_pseudo_likelihood_incr_single(rbm, v_batch, True)
                    # sum_pl_ += pl_val * B_
                    loss_val_ = single_beta_cd_loss(rbm, v_batch, cd_k=cd_k).item()
                    sum_loss_ += loss_val_ * B_

                    r_err = reconstruction_error_single(rbm, v_batch).detach().cpu().item()
                    sum_recon_ += r_err * B_

                    if supports_pseudo_likelihood:
                        pl_val = (
                            compute_pseudo_likelihood_incr_single(
                                rbm, v_batch, single_random_site=True
                            )
                            .detach()
                            .cpu()
                            .item()
                        )
                        sum_pl_ += pl_val * B_

            if cnt_ == 0:
                return 0.0, 0.0, 0.0
            return (
                sum_loss_ / float(cnt_),
                sum_recon_ / float(cnt_),
                sum_pl_ / float(cnt_),
            )

        # ----- SingleBeta pretrain loop for the `G` component -----
        # Reuse a GPU cache of the full dataset so both pretrain and evaluation
        # avoid repeated transfers.
        if (
            visible_cpu_cache is not None
            and visible_cpu_cache.numel() > 0
            and visible_cpu_cache.size(1) == visible_layout.total_dim
        ):
            base_dataset = cast(Any, dataset._base if hasattr(dataset, "_base") else dataset)
            onehot_all = visible_cpu_cache.to(device, non_blocking=True)
            bidx_all = base_dataset.bidx_cpu.to(device, non_blocking=True)
            seqid_all = base_dataset.seq_id_cpu.to(device, non_blocking=True)
        else:
            onehot_all, bidx_all, seqid_all = dataset.to_gpu_tensors(device)

        if pretrain_G:
            train_idx_tensor_G = torch.tensor(
                first_top_indices_train, dtype=torch.long, device=device
            )
            train_weights_G = torch.tensor(
                [dataset.get_full_record(i)[2] for i in first_top_indices_train],
                dtype=torch.float32,
                device=device,
            )

            print("\n=== [Pre-training SingleTemperatureRBM for G (First Round)] ===")
            pretrainG_dir = artifact_mgr.subdir("pretrainG")

            ep_list_preG: List[int] = []
            tr_loss_list_preG: List[float] = []
            te_loss_list_preG: List[float] = []
            tr_recon_list_preG: List[float] = []
            te_recon_list_preG: List[float] = []
            tr_pl_list_preG: List[float] = []
            te_pl_list_preG: List[float] = []
            dist_metrics_history_G: Dict[int, List[Dict[str, float]]] = {}

            N_train_G = train_idx_tensor_G.size(0)
            sample_probs_G = train_weights_G / train_weights_G.sum()

            if should_train_preG:
                for ep in range(epochs_pre_G):
                    single_rbm_G.train()
                    sum_loss = 0.0
                    step_cnt = (N_train_G + batch_size - 1) // batch_size
                    for _ in range(step_cnt):
                        idx_in_subset = torch.multinomial(
                            sample_probs_G, batch_size, replacement=True
                        )
                        batch_idx = train_idx_tensor_G[idx_in_subset]

                        v_batch = onehot_all[batch_idx]

                        optimizer_pre_G.zero_grad()
                        loss_ = single_beta_cd_loss(single_rbm_G, v_batch, cd_k=cd_k_pre)
                        loss_.backward()
                        optimizer_pre_G.step()

                        B_cur = v_batch.size(0)
                        sum_loss += loss_.item() * B_cur

                    cnt_data = N_train_G
                    avg_loss_train = sum_loss / cnt_data if cnt_data > 0 else 0.0

                    if (ep % light_interval_preG == 0) or (ep == epochs_pre_G - 1):
                        tr_loss, tr_recon, tr_pl = compute_single_rbm_metrics(
                            single_rbm_G, loader_first_top_train_G, device, cd_k_pre
                        )
                        te_loss, te_recon, te_pl = compute_single_rbm_metrics(
                            single_rbm_G, loader_first_top_test_G, device, cd_k_pre
                        )
                        print(
                            f"[Pretrain-G Ep={ep}/{epochs_pre_G}] "
                            f"lossTrain={tr_loss:.4f}, lossTest={te_loss:.4f}, "
                            f"reconTrain={tr_recon:.4f}, reconTest={te_recon:.4f}, "
                            f"plTrain={tr_pl:.4f}, plTest={te_pl:.4f}"
                        )

                        experiment_logger.log(
                            phase="pretrain_g",
                            epoch=ep,
                            split="train",
                            metrics={
                                "loss_epoch": avg_loss_train,
                                "loss_eval": tr_loss,
                                "recon": tr_recon,
                                "pseudo_likelihood": tr_pl,
                            },
                        )
                        experiment_logger.log(
                            phase="pretrain_g",
                            epoch=ep,
                            split="test",
                            metrics={
                                "loss_eval": te_loss,
                                "recon": te_recon,
                                "pseudo_likelihood": te_pl,
                            },
                        )

                        ep_list_preG.append(ep)
                        tr_loss_list_preG.append(tr_loss)
                        te_loss_list_preG.append(te_loss)
                        tr_recon_list_preG.append(tr_recon)
                        te_recon_list_preG.append(te_recon)
                        tr_pl_list_preG.append(tr_pl)
                        te_pl_list_preG.append(te_pl)
                        pretrain_history_path_G = artifact_mgr.path(
                            "pretrainG", f"pretrainG_history_epoch_{ep}.png"
                        )
                        plot_training_history(
                            epoch_list=ep_list_preG,
                            train_loss_list=tr_loss_list_preG,
                            test_loss_list=te_loss_list_preG,
                            train_recon_list=tr_recon_list_preG,
                            test_recon_list=te_recon_list_preG,
                            train_pl_list=tr_pl_list_preG,
                            test_pl_list=te_pl_list_preG,
                            out_path=str(pretrain_history_path_G),
                        )

                    if enable_heavy_logging and (
                        (ep % heavy_interval_preG == 0) or (ep == epochs_pre_G - 1)
                    ):
                        metrics_G = pretrain_evaluation_singleRBM(
                            rbm=single_rbm_G,
                            epoch=ep,
                            train_loader_full=DataLoader(
                                ds_train, batch_size=batch_size, shuffle=False, drop_last=False
                            ),
                            test_loader_full=DataLoader(
                                ds_test, batch_size=batch_size, shuffle=False, drop_last=False
                            ),
                            train_data_counts_map=train_data_counts_map,
                            test_data_counts_map=test_data_counts_map,
                            round_list=round_list,
                            data_counts_map_all=data_counts_map_all,
                            dataset=dataset,
                            out_dir=pretrainG_dir,
                            device=device,
                            top_n=100,
                            num_samples=samples_for_pretrain,
                            flag_E_or_G="G",
                            train_seqs=train_seqs,
                            test_seqs=test_seqs,
                        )
                        dist_metrics_history_G[ep] = metrics_G

                        plot_distribution_metrics_history(
                            distribution_metrics_history=dist_metrics_history_G,
                            round_list=[r_first],
                            out_path=str(
                                artifact_mgr.path(
                                    "pretrainG", f"dist_metrics_history_G_epoch_{ep}.png"
                                )
                            ),
                        )
                        for metric_entry in metrics_G or []:
                            experiment_logger.log(
                                phase="pretrain_g_distribution",
                                epoch=ep,
                                split=f"round_{r_first}",
                                metrics=metric_entry,
                            )

                    else:
                        print(f"[Pretrain-G Ep={ep}/{epochs_pre_G}] lossTrain={avg_loss_train:.4f}")
                        experiment_logger.log(
                            phase="pretrain_g",
                            epoch=ep,
                            split="train",
                            metrics={"loss_epoch": avg_loss_train},
                        )
            else:
                if load_pretrain_G_from:
                    checkpoint_G = load_tensor_payload(load_pretrain_G_from, map_location=device)
                    state_dict_G = checkpoint_G.get("model_state_dict", checkpoint_G)
                    single_rbm_G.load_state_dict(state_dict_G)
                    print(f"[INFO] Loaded single_rbm_G from {load_pretrain_G_from}")
                else:
                    print("[INFO] Skipping G pretrain (epochs_G <= 0)")

            pretrainG_path = artifact_mgr.path("pretrainG", "pretrained_single_rbm_G.pth")
            if load_pretrain_G_from:
                if Path(load_pretrain_G_from).resolve() != pretrainG_path.resolve():
                    shutil.copy2(load_pretrain_G_from, pretrainG_path)
            else:
                torch.save({"model_state_dict": single_rbm_G.state_dict()}, str(pretrainG_path))
                print(f"[INFO] saved single_rbm_G => {pretrainG_path}")

        if pretrain_E:
            print("\n=== [Pre-training E in MultiTemperatureRBM with frozen G (Final Round)] ===")

            pretrainE_dir = artifact_mgr.subdir("pretrainE")

            # Build the alias-table inputs for the final-round sampler.
            # The cumulative weights mirror the behaviour of the legacy alias
            # method while keeping the implementation explicit.
            train_indices_E = [
                i for i in train_indices if dataset.get_full_record(i)[1] == idx_final
            ]
            train_idx_tensor_E = torch.tensor(train_indices_E, dtype=torch.long, device=device)
            train_weights_E = torch.tensor(
                [dataset.get_full_record(i)[2] for i in train_indices_E],
                dtype=torch.float32,
                device=device,
            )
            cumw_E = train_weights_E.cumsum(dim=0)  # (N_E,)
            total_w_E = cumw_E[-1]  # Scalar total weight.
            if memory_debug_enabled():
                extra = (
                    f"train_idx_tensor_E={format_bytes(tensor_nbytes(train_idx_tensor_E))} "
                    f"(len={train_idx_tensor_E.numel()}), "
                    f"train_weights_E={format_bytes(tensor_nbytes(train_weights_E))}"
                )
                log_cuda_memory("pretrainE:indices_weights", device, extra=extra)

            # (1) Initialise the MultiTemperatureRBM and optionally seed it with the
            # `G` parameters produced by the SingleBeta pretrain.
            pretrain_model_E = MultiTemperatureRBM(
                D=D,
                Q=Q,
                hidden_units=int(D * hidden_units_factor_E),
                num_betas=num_betas,
                hidden_units_g=int(D * hidden_units_factor_G),
                l1_square_lambda=l1_square_lambda,
                beta_reg_lambda=0.0,
                l1_lambda=l1_lambda,
                diversity_lambda=diversity_lambda,
                use_non_negative=use_non_negative,
                visible_layout=visible_layout,
            ).to(device)
            if pretrain_G:
                # Copy the pretrained G parameters into the BetaPotts model so
                # E pretraining starts from a consistent state.
                checkpoint_G = load_tensor_payload(pretrainG_path, map_location=device)
                single_rbm_G.load_state_dict(checkpoint_G["model_state_dict"])
                with torch.no_grad():
                    pretrain_model_E.U.copy_(single_rbm_G.W)
                    pretrain_model_E.c_v.copy_(single_rbm_G.b_v)
                    pretrain_model_E.b_ht.copy_(single_rbm_G.b_h)

            else:
                with torch.no_grad():
                    # No G pretrain: initialise the shared parameters with zeros.
                    pretrain_model_E.U.copy_(torch.zeros_like(pretrain_model_E.U))
                    pretrain_model_E.c_v.copy_(torch.zeros_like(pretrain_model_E.c_v))
                    pretrain_model_E.b_ht.copy_(torch.zeros_like(pretrain_model_E.b_ht))
            if pretrain_model_E.beta_schedule.K > 2:
                pretrain_model_E.beta_schedule.diff_params.requires_grad_(False)

            # Always freeze the shared G parameters during the E-only pretrain.
            for p in (pretrain_model_E.U, pretrain_model_E.c_v, pretrain_model_E.b_ht):
                p.requires_grad = False

            if load_pretrain_E_from:
                checkpoint_E_loaded = load_tensor_payload(load_pretrain_E_from, map_location=device)
                state_dict_E = checkpoint_E_loaded.get("model_state_dict", checkpoint_E_loaded)
                pretrain_model_E.load_state_dict(state_dict_E)
                print(f"[INFO] Loaded E pretrain weights from {load_pretrain_E_from}")

            if memory_debug_enabled():
                params_bytes = sum(tensor_nbytes(p) for p in pretrain_model_E.parameters())
                log_cuda_memory(
                    "pretrainE:model_init",
                    device,
                    extra=f"MultiTemperatureRBM params={format_bytes(params_bytes)}",
                )

            # Optimise the E-specific parameters only.
            optimizer_pre_E = optim.AdamW(
                [pretrain_model_E.W, pretrain_model_E.b_v, pretrain_model_E.b_h],
                lr=lr_preE,
            )

            # (2) Contrastive divergence updates on the final-round subset. Only
            # the E-specific parameters are trainable at this stage.
            ep_list_preE: List[int] = []
            tr_loss_list_preE: List[float] = []
            te_loss_list_preE: List[float] = []
            tr_recon_list_preE: List[float] = []
            te_recon_list_preE: List[float] = []
            tr_pl_list_preE: List[float] = []
            te_pl_list_preE: List[float] = []
            dist_metrics_history_E: Dict[int, List[Dict[str, float]]] = {}

            if should_train_preE:
                for ep in range(epochs_pre_E):
                    pretrain_model_E.train()
                    sum_loss = 0.0
                    cnt = 0
                    if memory_debug_enabled():
                        log_cuda_memory(f"pretrainE:epoch_{ep}:start", device)

                    N_train_E = train_idx_tensor_E.size(0)
                    steps_per_ep = (N_train_E + batch_size - 1) // batch_size
                    for step_idx in range(steps_per_ep):
                        rand_vals = torch.rand(batch_size, device=device) * total_w_E
                        sel = torch.searchsorted(cumw_E, rand_vals)
                        batch_idx = train_idx_tensor_E[sel]

                        v_batch = onehot_all[batch_idx]
                        bidx_tensor = torch.full(
                            (v_batch.size(0),), idx_final, device=device, dtype=torch.long
                        )

                        if memory_debug_enabled() and step_idx == 0:
                            extra = f"v_batch={format_bytes(tensor_nbytes(v_batch))}"
                            log_cuda_memory(
                                f"pretrainE:epoch_{ep}:step0:after_fetch", device, extra=extra
                            )

                        optimizer_pre_E.zero_grad()
                        vneg, _ = pretrain_model_E(v_batch, bidx_tensor)

                        if memory_debug_enabled() and step_idx == 0:
                            log_cuda_memory(f"pretrainE:epoch_{ep}:step0:after_forward", device)
                        if memory_debug_enabled() and step_idx == steps_per_ep - 1:
                            log_cuda_memory(f"pretrainE:epoch_{ep}:step_last:after_forward", device)

                        loss_val, _, _ = compute_loss(
                            pretrain_model_E, v_batch, bidx_tensor, vneg, bidx_tensor
                        )
                        loss_val.backward()

                        if memory_debug_enabled() and step_idx == 0:
                            log_cuda_memory(f"pretrainE:epoch_{ep}:step0:after_backward", device)
                        if memory_debug_enabled() and step_idx == steps_per_ep - 1:
                            log_cuda_memory(
                                f"pretrainE:epoch_{ep}:step_last:after_backward", device
                            )

                        optimizer_pre_E.step()

                        if memory_debug_enabled() and step_idx == 0:
                            log_cuda_memory(f"pretrainE:epoch_{ep}:step0:after_step", device)
                        if memory_debug_enabled() and step_idx == steps_per_ep - 1:
                            log_cuda_memory(f"pretrainE:epoch_{ep}:step_last:after_step", device)

                        sum_loss += loss_val.item() * v_batch.size(0)
                        cnt += v_batch.size(0)

                    avg_loss = sum_loss / max(cnt, 1)

                    if memory_debug_enabled():
                        log_cuda_memory(f"pretrainE:epoch_{ep}:post_loop", device)

                    print(f"[Pretrain-E Ep={ep}/{epochs_pre_E}] avg_loss={avg_loss:.4f}")
                    experiment_logger.log(
                        phase="pretrain_e",
                        epoch=ep,
                        split="train",
                        metrics={"loss_epoch": avg_loss},
                    )
                    if (ep % light_interval_preE == 0) or (ep == epochs_pre_E - 1):
                        if memory_debug_enabled():
                            log_cuda_memory(f"pretrainE:epoch_{ep}:pre_metrics_train", device)
                        tr_loss, tr_recon, tr_pl = compute_beta_metrics(
                            pretrain_model_E,
                            loader_final_top_train_E,
                            device,
                            idx_final,
                            cd_k_pre,
                            pl_chunk_size=pre_cfg.pseudo_likelihood_chunk_size,
                        )
                        if memory_debug_enabled():
                            log_cuda_memory(f"pretrainE:epoch_{ep}:post_metrics_train", device)
                        te_loss, te_recon, te_pl = compute_beta_metrics(
                            pretrain_model_E,
                            loader_final_top_test_E,
                            device,
                            idx_final,
                            cd_k_pre,
                            pl_chunk_size=pre_cfg.pseudo_likelihood_chunk_size,
                        )
                        if memory_debug_enabled():
                            log_cuda_memory(f"pretrainE:epoch_{ep}:post_metrics_test", device)
                        ep_list_preE.append(ep)
                        tr_loss_list_preE.append(tr_loss)
                        te_loss_list_preE.append(te_loss)
                        tr_recon_list_preE.append(tr_recon)
                        te_recon_list_preE.append(te_recon)
                        tr_pl_list_preE.append(tr_pl)
                        te_pl_list_preE.append(te_pl)
                        history_path_e = artifact_mgr.path(
                            "pretrainE", f"pretrainE_history_epoch_{ep}.png"
                        )
                        plot_training_history(
                            epoch_list=ep_list_preE,
                            train_loss_list=tr_loss_list_preE,
                            test_loss_list=te_loss_list_preE,
                            train_recon_list=tr_recon_list_preE,
                            test_recon_list=te_recon_list_preE,
                            train_pl_list=tr_pl_list_preE,
                            test_pl_list=te_pl_list_preE,
                            out_path=str(history_path_e),
                        )
                        experiment_logger.log(
                            phase="pretrain_e",
                            epoch=ep,
                            split="train",
                            metrics={
                                "loss_eval": tr_loss,
                                "recon": tr_recon,
                                "pseudo_likelihood": tr_pl,
                            },
                        )
                        experiment_logger.log(
                            phase="pretrain_e",
                            epoch=ep,
                            split="test",
                            metrics={
                                "loss_eval": te_loss,
                                "recon": te_recon,
                                "pseudo_likelihood": te_pl,
                            },
                        )
                    if memory_debug_enabled():
                        log_cuda_memory(f"pretrainE:epoch_{ep}:end", device)
                if enable_heavy_logging and (
                    (ep % heavy_interval_preE == 0) or (ep == epochs_pre_E - 1)
                ):
                    dist_metrics = print_distribution_comparison(
                        rbm=pretrain_model_E,
                        data_counts_map=data_counts_map_all,
                        round_list=[r_final],
                        output_file=str(
                            artifact_mgr.path("pretrainE", f"dist_comp_E_epoch_{ep}.txt")
                        ),
                        samples_per_round=samples_for_pretrain,
                        device=device,
                        top_n=100,
                        epoch=ep,
                        train_data_counts_map=train_data_counts_map,
                        test_data_counts_map=test_data_counts_map,
                        id_to_seq=dataset.id_to_seq,
                        dataset=dataset,
                    )
                    dist_metrics_history_E[ep] = dist_metrics
                    fe_train = compute_free_energy_for_loader_by_beta_subset(
                        pretrain_model_E,
                        loader_final_top_train_E,
                        device,
                        max_samples_per_beta=samples_for_pretrain,
                    )
                    fe_test = compute_free_energy_for_loader_by_beta_subset(
                        pretrain_model_E,
                        loader_final_top_test_E,
                        device,
                        max_samples_per_beta=samples_for_pretrain,
                    )
                    fe_rand = compute_free_energy_for_random_data_by_beta(
                        pretrain_model_E,
                        num_samples=samples_for_pretrain,
                        D=D,
                        Q=Q,
                        beta_index=idx_final,
                        device=device,
                    )
                    plot_free_energy_histogram_by_beta(
                        energies_train_by_beta=fe_train,
                        energies_test_by_beta=fe_test,
                        energies_rand_by_beta={idx_final: fe_rand},
                        epoch=ep,
                        out_dir=str(pretrainE_dir),
                        bins=50,
                    )
                    plot_distribution_metrics_history(
                        distribution_metrics_history=dist_metrics_history_E,
                        round_list=[r_final],
                        out_path=str(
                            artifact_mgr.path("pretrainE", f"dist_metrics_history_E_epoch_{ep}.png")
                        ),
                    )
                    for metric_entry in dist_metrics or []:
                        experiment_logger.log(
                            phase="pretrain_e_distribution",
                            epoch=ep,
                            split=f"round_{r_final}",
                            metrics=metric_entry,
                        )
            elif load_pretrain_E_from:
                print("[INFO] Skipping E pretrain updates; using provided checkpoint")
            else:
                print("[INFO] Skipping E pretrain (epochs_E <= 0)")

            pretrainE_path = artifact_mgr.path(
                "pretrainE", "pretrained_E_in_MultiTemperatureRBM.pth"
            )
            if should_train_preE:
                with torch.no_grad():
                    betas = pretrain_model_E.beta_schedule().detach()
                    beta_max = betas[-1].item()

                    pretrain_model_E.W.mul_(beta_max)
                    pretrain_model_E.b_v.mul_(beta_max)
                    pretrain_model_E.b_h.mul_(beta_max)

                    if pretrain_model_E.beta_schedule.K > 2:
                        pretrain_model_E.beta_schedule.diff_params.data.fill_(-50.0)
                torch.save({"model_state_dict": pretrain_model_E.state_dict()}, str(pretrainE_path))
                print(f"[INFO] saved E-in-MultiTemperatureRBM => {pretrainE_path}")
            elif load_pretrain_E_from:
                if Path(load_pretrain_E_from).resolve() != pretrainE_path.resolve():
                    shutil.copy2(load_pretrain_E_from, pretrainE_path)
            else:
                torch.save({"model_state_dict": pretrain_model_E.state_dict()}, str(pretrainE_path))
        # -----------------------------
        # 6) Instantiate the main MultiTemperatureRBM and load pretrain weights
        # -----------------------------
        if epochs_main <= 0:
            print("[INFO] No main training epochs specified, exiting.")
            experiment_logger.close()
            return None

        if device.type == "cuda":
            torch.cuda.empty_cache()
            log_cuda_memory("trainer:post_pretrain_cache_clear", device)

        rbm = MultiTemperatureRBM(
            D=D,
            Q=Q,
            hidden_units=int(D * hidden_units_factor_E),  # number of E units
            num_betas=num_betas,
            hidden_units_g=int(D * hidden_units_factor_G),  # number of G units
            l1_square_lambda=l1_square_lambda,
            beta_reg_lambda=beta_reg_lambda,
            l1_lambda=l1_lambda,
            diversity_lambda=diversity_lambda,
            use_non_negative=use_non_negative,
            visible_layout=visible_layout,
        ).to(device)

        # Copy the pretrained E parameters when available.
        if pretrain_E:
            checkpoint_E = load_tensor_payload(pretrainE_path, map_location=device)
            # `pretrain_model_E` is the MultiTemperatureRBM used during the E pretrain phase.
            pretrain_model_E.load_state_dict(checkpoint_E["model_state_dict"])
            with torch.no_grad():
                # Copy the E parameters scaled by beta_max back into the main model.
                beta_max = rbm.beta_schedule().to(device)[-1].item()
                rbm.W.copy_(pretrain_model_E.W / beta_max)
                rbm.b_v.copy_(pretrain_model_E.b_v / beta_max)
                rbm.b_h.copy_(pretrain_model_E.b_h / beta_max)
            print("[INFO] Copied E parameters from pretrained MultiTemperatureRBM to main model")

        # Copy over the pretrained G parameters when available.
        if pretrain_G:
            checkpoint_G = load_tensor_payload(pretrainG_path, map_location=device)
            single_rbm_G.load_state_dict(checkpoint_G["model_state_dict"])
            with torch.no_grad():
                rbm.U.copy_(single_rbm_G.W)  # G parameters are not beta-scaled.
                rbm.c_v.copy_(single_rbm_G.b_v)
                rbm.b_ht.copy_(single_rbm_G.b_h)
            print("[INFO] Copied G parameters from single_rbm_G to MultiTemperatureRBM")

        # ----- freeze_g: zero-out and freeze all G(s) parameters -----
        if freeze_g:
            with torch.no_grad():
                for p_name in (
                    "U",
                    "c_v",
                    "b_ht",
                    "U_msa",
                    "c_msa",
                    "U_dot",
                    "c_dot",
                    "U_cluster",
                    "c_cluster",
                    "U_cont",
                    "c_cont",
                ):
                    param_to_freeze = getattr(rbm, p_name, None)
                    if param_to_freeze is not None and isinstance(
                        param_to_freeze, torch.nn.Parameter
                    ):
                        param_to_freeze.zero_()
                        param_to_freeze.requires_grad_(False)
            print("[INFO] freeze_g=True: all G(s) parameters zeroed and frozen")

        # Optimiser / scheduler mirror the legacy configuration: shared learning
        # rates for E/G parameters and optional beta schedule learning when the
        # schedule exposes diff parameters.
        def _filter_params(params: list[torch.nn.Parameter | None]) -> list[torch.nn.Parameter]:
            return [p for p in params if p is not None and p.requires_grad]

        param_groups = []
        base_params = _filter_params([rbm.W, rbm.b_v, rbm.b_h])
        if base_params:
            param_groups.append({"params": base_params, "lr": lr_main})
        g_params = _filter_params([rbm.U, rbm.c_v, rbm.b_ht])
        if g_params:
            param_groups.append({"params": g_params, "lr": lr_main})
        if rbm.beta_schedule.K > 2:
            param_groups.append({"params": rbm.beta_schedule.diff_params, "lr": lr_beta})

        optimizer = optim.AdamW(
            param_groups,
            weight_decay=weight_decay,
            betas=adam_betas,
        )
        steps_per_epoch = (len(train_indices) // batch_size) + 1
        total_steps_main = steps_per_epoch * epochs_main
        # Build per-group max_lr list that matches the actual number of param_groups.
        max_lr_list: list[float] = []
        for pg in param_groups:
            max_lr_list.append(cast(float, pg["lr"]))
        max_lr_value: float | List[float] = max_lr_list if len(max_lr_list) > 1 else max_lr_list[0]

        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr_value,
            total_steps=total_steps_main,
            pct_start=pct_start,
            anneal_strategy="cos",
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            three_phase=three_phase,
            cycle_momentum=cycle_momentum,
            base_momentum=base_momentum,
            max_momentum=max_momentum,
        )

        # scheduler = ReduceLROnPlateau(
        #     optimizer,
        #     mode="min",
        #     factor=factor_reduce,
        #     patience=patience_reduce,
        #     min_lr=min_lr,
        #     threshold=threshold_reduce,
        # )

        start_epoch = 0
        if resume:
            checkpoint_resume = checkpoint_mgr.load_latest(device)
            if checkpoint_resume:
                latest_path = checkpoint_resume.get("checkpoint_path")
                rbm.load_state_dict(checkpoint_resume["model_state_dict"])
                optimizer.load_state_dict(checkpoint_resume["optimizer_state_dict"])
                if "scheduler_state_dict" in checkpoint_resume:
                    scheduler.load_state_dict(checkpoint_resume["scheduler_state_dict"])
                start_epoch = checkpoint_resume["epoch"] + 1
                if latest_path:
                    print(f"[INFO] Resumed from {latest_path} (epoch={checkpoint_resume['epoch']})")

        # Derive the activation sparsity target probability (if enabled).
        H_E = D * hidden_units_factor_E
        if target_active_units > 0 and H_E > 0:
            target_sparsity_p = float(target_active_units) / H_E
            print(
                f"[INFO] Activation Sparsity Target: {target_active_units} units => {target_sparsity_p:.4f} probability"
            )
        else:
            target_sparsity_p = 0.0

        epoch_list = []
        epoch_list_for_plot = []

        train_loss_list = []
        test_loss_list = []
        train_recon_list = []
        test_recon_list = []
        train_pl_list = []
        test_pl_list = []
        epoch_metrics_map: Dict[int, Dict[str, float]] = {}

        round_recon_history_train: Dict[int, Dict[int, float]] = {}
        round_recon_history_test: Dict[int, Dict[int, float]] = {}
        round_pl_history_train: Dict[int, Dict[int, float]] = {}
        round_pl_history_test: Dict[int, Dict[int, float]] = {}

        distribution_metrics_history: Dict[int, List[Dict[str, float]]] = {}
        betas_history: List[Tuple[int, np.ndarray]] = []
        params_history: List[Tuple[int, float, float, float, float, float, float]] = []

        epoch_time_list: List[float] = []
        step_time_list: List[float] = []
        mem_alloc_list: List[float] = []
        mem_reserved_list: List[float] = []

        # Initial persistent chains for PCD mode (one chain per sample per β).
        persistent_buffers = None
        if use_pcd:
            chain_count = batch_size
            persistent_buffers = []
            persistent_bytes = 0
            for _ in range(num_betas):
                buf = torch.zeros(chain_count, visible_layout.total_dim, device=device)
                cats_2d = torch.randint(Q, (chain_count, D), device=device)
                base_onehot = F.one_hot(cats_2d, num_classes=Q).float().view(chain_count, D * Q)
                if visible_layout.base_dim:
                    buf[:, visible_layout.base_slice] = base_onehot

                if (
                    visible_layout.sequence_attr_cluster_dim
                    and visible_layout.sequence_cluster_slice is not None
                ):
                    cluster_probs = torch.full(
                        (chain_count, visible_layout.sequence_attr_cluster_dim),
                        1.0 / visible_layout.sequence_attr_cluster_dim,
                        device=device,
                    )
                    cluster_idx = torch.multinomial(cluster_probs, 1)
                    cluster_onehot = torch.zeros_like(cluster_probs).scatter_(1, cluster_idx, 1.0)
                    buf[:, visible_layout.sequence_cluster_slice] = cluster_onehot

                if visible_layout.sequence_composition_slice is not None:
                    width = (
                        visible_layout.sequence_composition_slice.stop
                        - visible_layout.sequence_composition_slice.start
                    )
                    buf[:, visible_layout.sequence_composition_slice] = torch.rand(
                        chain_count, width, device=device
                    )
                if visible_layout.sequence_numeric_slice is not None:
                    width = (
                        visible_layout.sequence_numeric_slice.stop
                        - visible_layout.sequence_numeric_slice.start
                    )
                    buf[:, visible_layout.sequence_numeric_slice] = torch.rand(
                        chain_count, width, device=device
                    )

                if visible_layout.msa_tokens and visible_layout.msa_slice is not None:
                    rows = torch.arange(chain_count, device=device)
                    for pos in range(D):
                        cats = torch.randint(
                            visible_layout.msa_tokens, (chain_count,), device=device
                        )
                        offset = visible_layout.msa_slice.start + pos * visible_layout.msa_tokens
                        buf[rows, offset + cats] = 1.0

                if memory_debug_enabled():
                    persistent_bytes += tensor_nbytes(buf)
                persistent_buffers.append(buf)
            if memory_debug_enabled():
                extra = (
                    f"persistent_buffers={format_bytes(persistent_bytes)} "
                    f"(num_betas={num_betas}, batch={batch_size})"
                )
                log_cuda_memory("trainer:persistent_buffers_init", device, extra=extra)

        print("\n=== [Main Training MultiTemperatureRBM] ===")
        # --------------------------------------
        # Main training loop
        # --------------------------------------
        for ep in range(start_epoch, epochs_main):
            print(f"\n== [Epoch {ep}/{epochs_main}] ==")
            start_time = time.time()
            rbm.train()
            sum_loss_ep = 0.0
            count_train_ep = 0
            step_count = 0
            step_sum_time = 0.0
            avg_test_loss: Optional[float] = None

            # Training splits into two execution modes:
            #   • CPU loaders stream mini-batches from the host and move them onto the
            #     target device on demand.
            #   • GPU caching reuses alias-sampled indices so batches are formed
            #     directly on the device without host interaction.
            if not use_gpu_sampling:
                # CPU-backed path: move each batch onto the device on demand.
                for batch in train_loader_eval:
                    v_batch_cpu, bidx_batch_cpu = _extract_visible_and_beta(batch)
                    step_start = time.time()
                    B_ = v_batch_cpu.size(0)
                    count_train_ep += B_
                    v_batch = v_batch_cpu.to(device)
                    bidx_batch = bidx_batch_cpu.to(device)

                    optimizer.zero_grad()
                    if use_pcd:
                        total_batch_loss = torch.tensor(0.0, device=device)
                        unique_betas = bidx_batch.unique()
                        # Maintain one persistent Gibbs chain per β so contrastive
                        # divergence mirrors the legacy alias-method implementation.
                        for b_ in unique_betas:
                            mask_ = bidx_batch == b_
                            v_sub = v_batch[mask_]
                            size_sub = v_sub.size(0)
                            if size_sub == 0:
                                continue
                            # Ensure the persistent buffer can host the sub-batch.
                            buf = persistent_buffers[b_]
                            chain_count = buf.size(0)
                            if size_sub > chain_count:
                                # Sub-batch bigger than chain cache: trim randomly.
                                perm = torch.randperm(size_sub, device=device)[:chain_count]
                                v_sub = v_sub[perm]
                                size_sub = chain_count
                            buf_sub = buf[:size_sub]
                            for _ in range(cd_steps_main):
                                buf_sub, _ = rbm(
                                    buf_sub,
                                    torch.full((size_sub,), b_, device=device, dtype=torch.long),
                                )
                            persistent_buffers[b_][:size_sub] = buf_sub
                            neg_samples = buf_sub
                            neg_bidx = torch.full((size_sub,), b_, device=device, dtype=torch.long)
                            loss_val_sub, _, _ = compute_loss(
                                rbm,
                                v_sub,
                                torch.full((size_sub,), b_, device=device, dtype=torch.long),
                                neg_samples,
                                neg_bidx,
                            )
                            total_batch_loss += loss_val_sub * float(size_sub)

                        # Activation sparsity loss (applied only on the final round).
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            # Obtain activation probabilities for the forward pass.
                            _, (p_h_E_positive, _) = rbm.sample_h(v_batch, bidx_batch)

                            if p_h_E_positive is not None:
                                final_round_mask = bidx_batch == idx_final
                                if final_round_mask.any():
                                    p_h_final_round = p_h_E_positive[final_round_mask]
                                    sparsity_loss = compute_activation_sparsity_loss(
                                        p_h_final_round, target_sparsity_p
                                    )
                                    total_batch_loss += activation_sparsity_lambda * sparsity_loss

                        total_batch_loss = total_batch_loss / float(B_)
                        total_batch_loss.backward()
                        optimizer.step()
                        scheduler.step()

                        if use_non_negative:
                            with torch.no_grad():
                                rbm.W.clamp_(min=0)
                                rbm.U.clamp_(min=0)
                                if rbm.W_dot is not None:
                                    rbm.W_dot.clamp_(min=0)
                                if rbm.U_dot is not None:
                                    rbm.U_dot.clamp_(min=0)

                        sum_loss_ep += total_batch_loss.item() * B_
                    else:
                        vneg = v_batch.clone()
                        for _ in range(cd_steps_main):
                            vneg, _ = rbm(vneg, bidx_batch)
                        loss_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)

                        # Activation sparsity loss (applied only on the final round).
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            _, (p_h_E_positive, _) = rbm.sample_h(v_batch, bidx_batch)

                            if p_h_E_positive is not None:
                                final_round_mask = bidx_batch == idx_final
                                if final_round_mask.any():
                                    p_h_final_round = p_h_E_positive[final_round_mask]
                                    sparsity_loss = compute_activation_sparsity_loss(
                                        p_h_final_round, target_sparsity_p
                                    )
                                    loss_val += activation_sparsity_lambda * sparsity_loss

                        loss_val.backward()
                        optimizer.step()
                        scheduler.step()

                        if use_non_negative:
                            with torch.no_grad():
                                rbm.W.clamp_(min=0)
                                rbm.U.clamp_(min=0)
                                if rbm.W_dot is not None:
                                    rbm.W_dot.clamp_(min=0)
                                if rbm.U_dot is not None:
                                    rbm.U_dot.clamp_(min=0)

                        sum_loss_ep += loss_val.item() * B_

                    step_count += 1
                    step_sum_time += time.time() - step_start

            else:
                # GPU-backed path: sample directly from the cached tensors using
                # the alias-table style cumulative weights.
                assert train_idx_tensor is not None
                assert all_onehot is not None
                assert all_bidx is not None
                N_train = train_idx_tensor.size(0)
                cumw = train_weights.cumsum(dim=0)  # (N_train,)
                total_w = cumw[-1]
                step_idx = 0
                while step_idx * batch_size < N_train:
                    step_start = time.time()
                    rand_vals = torch.rand(batch_size, device=device) * total_w
                    idxs = torch.searchsorted(cumw, rand_vals)  # (batch_size,)
                    sample_idxs = train_idx_tensor[idxs]
                    v_batch = all_onehot[sample_idxs]
                    bidx_batch = all_bidx[sample_idxs]

                    optimizer.zero_grad()
                    if use_pcd:
                        total_batch_loss = torch.tensor(0.0, device=device)
                        unique_betas = bidx_batch.unique()
                        # Reuse the same per-β persistent buffers as the CPU path,
                        # but batches are drawn via the GPU-side alias sampler.
                        for b_ in unique_betas:
                            mask_ = bidx_batch == b_
                            v_sub = v_batch[mask_]
                            size_sub = v_sub.size(0)
                            if size_sub == 0:
                                continue
                            buf = persistent_buffers[b_]
                            chain_count = buf.size(0)
                            if size_sub > chain_count:
                                perm = torch.randperm(size_sub, device=device)[:chain_count]
                                v_sub = v_sub[perm]
                                size_sub = chain_count
                            buf_sub = buf[:size_sub]
                            for _ in range(cd_steps_main):
                                buf_sub, _ = rbm(
                                    buf_sub,
                                    torch.full((size_sub,), b_, device=device, dtype=torch.long),
                                )
                            persistent_buffers[b_][:size_sub] = buf_sub
                            neg_samples = buf_sub
                            neg_bidx = torch.full((size_sub,), b_, device=device, dtype=torch.long)
                            loss_val_sub, _, _ = compute_loss(
                                rbm,
                                v_sub,
                                torch.full((size_sub,), b_, device=device, dtype=torch.long),
                                neg_samples,
                                neg_bidx,
                            )
                            total_batch_loss += loss_val_sub * float(size_sub)

                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            _, (p_h_E_positive, _) = rbm.sample_h(v_batch, bidx_batch)

                            if p_h_E_positive is not None:
                                final_round_mask = bidx_batch == idx_final
                                if final_round_mask.any():
                                    p_h_final_round = p_h_E_positive[final_round_mask]
                                    sparsity_loss = compute_activation_sparsity_loss(
                                        p_h_final_round, target_sparsity_p
                                    )
                                    total_batch_loss += activation_sparsity_lambda * sparsity_loss

                        total_batch_loss = total_batch_loss / float(batch_size)
                        total_batch_loss.backward()

                        if enable_heavy_logging and ep == start_epoch and step_idx == 0:
                            debug_dir = artifact_mgr.subdir("debug_initial")
                            print("[DEBUG] Computing pre-update distribution diagnostics …")

                            # Free-energy histograms by β.
                            if not use_gpu_sampling:
                                train_loader_for_fe = (
                                    train_loader if train_loader is not None else train_loader_eval
                                )
                                test_loader_for_fe = (
                                    test_loader if test_loader is not None else test_loader_eval
                                )
                            else:
                                train_loader_for_fe = DataLoader(ds_train, batch_size=batch_size)
                                test_loader_for_fe = DataLoader(ds_test, batch_size=batch_size)

                            train_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                                rbm,
                                cast(DataLoader[BatchTuple], train_loader_for_fe),
                                device,
                                max_samples_per_beta=samples_for_distribution_main,
                            )
                            test_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                                rbm,
                                cast(DataLoader[BatchTuple], test_loader_for_fe),
                                device,
                                max_samples_per_beta=samples_for_distribution_main,
                            )
                            random_energies_by_beta = {}
                            for bidx_ in range(num_betas):
                                random_energies_by_beta[bidx_] = (
                                    compute_free_energy_for_random_data_by_beta(
                                        rbm,
                                        samples_for_distribution_main,
                                        D,
                                        Q,
                                        bidx_,
                                        device,
                                    )
                                )

                            plot_free_energy_histogram_by_beta(
                                train_energies_by_beta,
                                test_energies_by_beta,
                                random_energies_by_beta,
                                epoch=ep,
                                out_dir=str(debug_dir),
                            )

                            plot_marginal_distribution_comparison_by_round(
                                rbm=rbm,
                                dataset=dataset,
                                round_list=round_list,
                                out_dir=str(debug_dir),
                                epoch=ep,
                                device=device,
                                num_samples=samples_per_round_main,
                                burn_in=50,
                                file_prefix="main_rbm_",
                            )
                            dist_comp_file = artifact_mgr.path(
                                "debug_initial",
                                f"distribution_comparison_epoch_{ep}.txt",
                            )
                            metrics_by_round = print_distribution_comparison(
                                rbm=rbm,
                                data_counts_map=data_counts_map_all,
                                round_list=round_list,
                                output_file=str(dist_comp_file),
                                samples_per_round=samples_per_round_main,
                                device=device,
                                top_n=100,
                                epoch=ep,
                                train_data_counts_map=train_data_counts_map,
                                test_data_counts_map=test_data_counts_map,
                                id_to_seq=dataset.id_to_seq,
                                dataset=dataset,
                            )

                        optimizer.step()
                        scheduler.step()
                        if use_non_negative:
                            with torch.no_grad():
                                rbm.W.clamp_(min=0)
                                rbm.U.clamp_(min=0)
                                if rbm.W_dot is not None:
                                    rbm.W_dot.clamp_(min=0)
                                if rbm.U_dot is not None:
                                    rbm.U_dot.clamp_(min=0)
                        # scheduler.step(metrics=total_batch_loss)
                        sum_loss_ep += total_batch_loss.item() * batch_size
                    else:
                        vneg = v_batch.clone()
                        for _ in range(cd_steps_main):
                            vneg, _ = rbm(vneg, bidx_batch)
                        loss_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)
                        # Activation sparsity loss (applied only on the final round).
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            _, (p_h_E_positive, _) = rbm.sample_h(v_batch, bidx_batch)

                            if p_h_E_positive is not None:
                                final_round_mask = bidx_batch == idx_final
                                if final_round_mask.any():
                                    p_h_final_round = p_h_E_positive[final_round_mask]
                                    sparsity_loss = compute_activation_sparsity_loss(
                                        p_h_final_round, target_sparsity_p
                                    )
                                    loss_val += activation_sparsity_lambda * sparsity_loss

                        loss_val.backward()
                        optimizer.step()
                        if use_non_negative:
                            with torch.no_grad():
                                rbm.W.clamp_(min=0)
                                rbm.U.clamp_(min=0)
                                if rbm.W_dot is not None:
                                    rbm.W_dot.clamp_(min=0)
                                if rbm.U_dot is not None:
                                    rbm.U_dot.clamp_(min=0)
                        scheduler.step()
                        sum_loss_ep += loss_val.item() * batch_size

                    count_train_ep += batch_size
                    step_count += 1
                    step_sum_time += time.time() - step_start
                    step_idx += 1

            epoch_time = time.time() - start_time
            epoch_time_list.append(epoch_time)
            epoch_list.append(ep)
            if step_count > 0:
                step_time_list.append(step_sum_time / step_count * 1000.0)
            else:
                step_time_list.append(0.0)

            if device.type != "cpu":
                alloc, reserved = compute_timing_memory(device)
                mem_alloc_list.append(alloc)
                mem_reserved_list.append(reserved)
            else:
                mem_alloc_list.append(0.0)
                mem_reserved_list.append(0.0)

            # Light evaluation: periodic checkpointing + summary metrics + plots.
            if (ep % light_interval_main == 0) or (ep == epochs_main - 1):
                print(f"[INFO] Start light eval at Epoch {ep}")

                rbm.eval()

                # Save checkpoint snapshot.
                sum_test_loss_ = 0.0
                sum_test_count_ = 0

                if not use_gpu_sampling:
                    for batch in test_loader_eval:
                        v_batch_cpu, bidx_batch_cpu = _extract_visible_and_beta(batch)
                        Bv_ = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        sum_test_count_ += Bv_
                        vneg = v_batch.clone()
                        for _ in range(cd_steps_main):
                            vneg, _ = rbm(vneg, bidx_batch)
                        l_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)
                        sum_test_loss_ += l_val.item() * Bv_
                else:
                    assert test_idx_tensor is not None
                    assert all_onehot is not None
                    assert all_bidx is not None
                    N_test = test_idx_tensor.size(0)
                    cumw_test = test_weights.cumsum(dim=0)
                    total_w_test = cumw_test[-1]
                    step_idx_test = 0
                    while step_idx_test * batch_size < N_test:
                        rand_vals = torch.rand(batch_size, device=device) * total_w_test
                        idxs_test = torch.searchsorted(cumw_test, rand_vals)
                        sample_idxs = test_idx_tensor[idxs_test]
                        v_batch = all_onehot[sample_idxs]
                        bidx_batch = all_bidx[sample_idxs]
                        Bv_ = batch_size
                        sum_test_count_ += Bv_
                        vneg = v_batch.clone()
                        for _ in range(cd_steps_main):
                            vneg, _ = rbm(vneg, bidx_batch)
                        l_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)
                        sum_test_loss_ += l_val.item() * Bv_
                        step_idx_test += 1

                # 2) Reconstruction error (train / test).
                if not use_gpu_sampling:
                    sum_recon_train = 0.0
                    cnt_recon_train = 0
                    for batch in train_loader_eval:
                        v_batch_cpu, bidx_batch_cpu = _extract_visible_and_beta(batch)
                        batch_size_train = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                        sum_recon_train += err_ * batch_size_train
                        cnt_recon_train += batch_size_train
                    avg_recon_train = sum_recon_train / max(cnt_recon_train, 1e-12)
                else:
                    assert gpu_sampling is not None
                    train_onehot_cache, train_bidx_cache = gpu_sampling.materialise_train()
                    recon_dict_train, _ = compute_round_wise_recon_and_pl(
                        rbm,
                        train_onehot_cache,
                        train_bidx_cache,
                        device,
                        num_betas,
                        cd_steps=cd_steps_main,
                        single_random_site=True,
                        batch_size=batch_size,
                        pl_chunk_size=main_cfg.pseudo_likelihood_chunk_size,
                    )
                    numerator = 0.0
                    denom = 0.0
                    for r_i in range(num_betas):
                        val = recon_dict_train.get(r_i, None)
                        if val is not None and round_weight_train[r_i] > 0:
                            numerator += round_weight_train[r_i] * val
                            denom += round_weight_train[r_i]
                    avg_recon_train = numerator / max(denom, 1e-12)

                if not use_gpu_sampling:
                    sum_recon_test = 0.0
                    cnt_recon_test = 0
                    for batch in test_loader_eval:
                        v_batch_cpu, bidx_batch_cpu = _extract_visible_and_beta(batch)
                        batch_size_test = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                        sum_recon_test += err_ * batch_size_test
                        cnt_recon_test += batch_size_test
                    avg_recon_test = sum_recon_test / max(cnt_recon_test, 1e-12)
                else:
                    assert gpu_sampling is not None
                    test_onehot_cache, test_bidx_cache = gpu_sampling.materialise_test()
                    recon_dict_test, _ = compute_round_wise_recon_and_pl(
                        rbm,
                        test_onehot_cache,
                        test_bidx_cache,
                        device,
                        num_betas,
                        cd_steps=cd_steps_main,
                        single_random_site=True,
                        batch_size=batch_size,
                        pl_chunk_size=main_cfg.pseudo_likelihood_chunk_size,
                    )
                    numerator = 0.0
                    denom = 0.0
                    for r_i in range(num_betas):
                        val = recon_dict_test.get(r_i, None)
                        if val is not None and round_weight_test[r_i] > 0:
                            numerator += round_weight_test[r_i] * val
                            denom += round_weight_test[r_i]
                    avg_recon_test = numerator / max(denom, 1e-12)

                # 3) Round-wise reconstruction error & pseudo-likelihood.
                if use_gpu_sampling:
                    assert gpu_sampling is not None
                    train_onehot_eval, train_bidx_eval = gpu_sampling.materialise_train()
                    test_onehot_eval, test_bidx_eval = gpu_sampling.materialise_test()
                else:
                    base_visible_cpu = (
                        visible_cpu_cache if visible_cpu_cache is not None else dataset.onehot_cpu
                    )
                    train_onehot_eval = base_visible_cpu.to(device)
                    train_bidx_eval = dataset.bidx_cpu.to(device)
                    test_onehot_eval = base_visible_cpu.to(device)
                    test_bidx_eval = dataset.bidx_cpu.to(device)

                recon_dict_tr, pl_dict_tr = compute_round_wise_recon_and_pl(
                    rbm,
                    train_onehot_eval,
                    train_bidx_eval,
                    device,
                    num_betas,
                    cd_steps=cd_steps_main,
                    single_random_site=True,
                    batch_size=batch_size,
                    pl_chunk_size=main_cfg.pseudo_likelihood_chunk_size,
                )
                recon_dict_te, pl_dict_te = compute_round_wise_recon_and_pl(
                    rbm,
                    test_onehot_eval,
                    test_bidx_eval,
                    device,
                    num_betas,
                    cd_steps=cd_steps_main,
                    single_random_site=True,
                    batch_size=batch_size,
                    pl_chunk_size=main_cfg.pseudo_likelihood_chunk_size,
                )
                # Aggregate -log pseudo-likelihood across rounds.
                sum_w_train = sum_val_train = sum_w_test = sum_val_test = 0.0
                for r_i in range(num_betas):
                    pl_tr_i = pl_dict_tr.get(r_i, None)
                    if pl_tr_i is not None and round_weight_train[r_i] > 0:
                        sum_w_train += round_weight_train[r_i]
                        sum_val_train += round_weight_train[r_i] * pl_tr_i
                    pl_te_i = pl_dict_te.get(r_i, None)
                    if pl_te_i is not None and round_weight_test[r_i] > 0:
                        sum_w_test += round_weight_test[r_i]
                        sum_val_test += round_weight_test[r_i] * pl_te_i
                overall_pl_train = sum_val_train / max(sum_w_train, 1e-12)
                overall_pl_test = sum_val_test / max(sum_w_test, 1e-12)
                round_recon_history_train[ep] = recon_dict_tr
                round_recon_history_test[ep] = recon_dict_te
                round_pl_history_train[ep] = pl_dict_tr
                round_pl_history_test[ep] = pl_dict_te

                if use_gpu_sampling and subset_recycling and gpu_sampling is not None:
                    gpu_sampling.drop_subset_caches()

                avg_train_loss = sum_loss_ep / max(count_train_ep, 1e-12)
                avg_test_loss = sum_test_loss_ / max(sum_test_count_, 1e-12)

                train_loss_list.append(avg_train_loss)
                test_loss_list.append(avg_test_loss)

                train_recon_list.append(avg_recon_train)
                test_recon_list.append(avg_recon_test)

                train_pl_list.append(overall_pl_train)
                test_pl_list.append(overall_pl_test)

                experiment_logger.log(
                    phase="main",
                    epoch=ep,
                    split="train",
                    metrics={
                        "loss": avg_train_loss,
                        "recon": avg_recon_train,
                        "pseudo_likelihood": overall_pl_train,
                    },
                )
                experiment_logger.log(
                    phase="main",
                    epoch=ep,
                    split="test",
                    metrics={
                        "loss": avg_test_loss,
                        "recon": avg_recon_test,
                        "pseudo_likelihood": overall_pl_test,
                    },
                )

                epoch_list_for_plot.append(ep)
                checkpoint_mgr.save(
                    epoch=ep,
                    model_state=rbm.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                )
                training_curves_path = output_dir / f"training_curves_epoch_{ep}.png"
                plot_training_history(
                    epoch_list=epoch_list_for_plot,
                    train_loss_list=train_loss_list,
                    test_loss_list=test_loss_list,
                    train_recon_list=train_recon_list,
                    test_recon_list=test_recon_list,
                    train_pl_list=train_pl_list,
                    test_pl_list=test_pl_list,
                    out_path=str(training_curves_path),
                )
                cur_betas = rbm.beta_schedule().detach().cpu().numpy()
                betas_history.append((ep, cur_betas))
                plot_beta_history(betas_history, str(output_dir), ep)

                # 10) Parameter statistics plots.
                def _param_abs_mean(param: Optional[torch.nn.Parameter]) -> float:
                    if param is None:
                        return 0.0
                    return float(param.data.abs().mean().item())

                cur_w_mean = _param_abs_mean(rbm.W)
                cur_bv_mean = _param_abs_mean(rbm.b_v)
                cur_bh_mean = _param_abs_mean(rbm.b_h)
                cur_u_mean = _param_abs_mean(rbm.U)
                cur_cv_mean = _param_abs_mean(rbm.c_v)
                cur_bht_mean = _param_abs_mean(rbm.b_ht)
                params_history.append(
                    (
                        ep,
                        cur_w_mean,
                        cur_bv_mean,
                        cur_bh_mean,
                        cur_u_mean,
                        cur_cv_mean,
                        cur_bht_mean,
                    )
                )
                plot_rbm_params_stats(params_history, str(output_dir), ep)

                # 11) Round-wise metric history plots.
                round_metrics_fig = artifact_mgr.path(f"round_wise_metrics_history_epoch_{ep}.png")
                plot_round_wise_metrics_history(
                    round_list,
                    round_recon_history_train,
                    round_recon_history_test,
                    round_pl_history_train,
                    round_pl_history_test,
                    str(round_metrics_fig),
                )

                # Training history / parameter stats / beta schedule history continue here.
            else:
                avg_train_loss = sum_loss_ep / max(count_train_ep, 1e-12)
                print(f"(epoch={ep}) train_loss={avg_train_loss:.4f} [no test evaluation now]")
                experiment_logger.log(
                    phase="main",
                    epoch=ep,
                    split="train",
                    metrics={"loss": avg_train_loss},
                )

            epoch_metrics: Dict[str, float] = {
                "epoch_index": int(ep),
                "train_loss": float(avg_train_loss),
                "loss_estimate": float(avg_train_loss),
            }
            if avg_test_loss is not None:
                epoch_metrics["test_loss"] = float(avg_test_loss)
            epoch_metrics_map[ep] = epoch_metrics

            # Heavy evaluation: distribution comparison / free-energy histograms
            # / Top-N motif summaries / marginal plots.
            # These artefacts are expensive but ensure parity with the original
            # notebooks, so they run on the same cadence as the legacy script.
            if enable_heavy_logging and (
                (ep % heavy_interval_main == 0) or (ep == epochs_main - 1)
            ):
                print(f"[INFO] Start heavy eval at Epoch {ep}")

                # 5) Persist distribution comparisons and metrics snapshots.
                dist_comp_file = artifact_mgr.path(f"distribution_comparison_epoch_{ep}.txt")
                metrics_by_round = print_distribution_comparison(
                    rbm=rbm,
                    data_counts_map=data_counts_map_all,
                    round_list=round_list,
                    output_file=str(dist_comp_file),
                    samples_per_round=samples_per_round_main,
                    device=device,
                    top_n=100,
                    epoch=ep,
                    train_data_counts_map=train_data_counts_map,
                    test_data_counts_map=test_data_counts_map,
                    id_to_seq=dataset.id_to_seq,
                    dataset=dataset,
                )

                # 6) Free-energy histograms by β.
                if not use_gpu_sampling:
                    train_loader_for_fe = (
                        train_loader if train_loader is not None else train_loader_eval
                    )
                    test_loader_for_fe = (
                        test_loader if test_loader is not None else test_loader_eval
                    )
                else:
                    train_loader_for_fe = DataLoader(ds_train, batch_size=batch_size)
                    test_loader_for_fe = DataLoader(ds_test, batch_size=batch_size)

                train_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                    rbm,
                    cast(DataLoader[BatchTuple], train_loader_for_fe),
                    device,
                    max_samples_per_beta=samples_for_distribution_main,
                )
                test_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                    rbm,
                    cast(DataLoader[BatchTuple], test_loader_for_fe),
                    device,
                    max_samples_per_beta=samples_for_distribution_main,
                )
                random_energies_by_beta = {}
                for bidx_ in range(num_betas):
                    random_energies_by_beta[bidx_] = compute_free_energy_for_random_data_by_beta(
                        rbm, samples_for_distribution_main, D, Q, bidx_, device
                    )
                plot_free_energy_histogram_by_beta(
                    train_energies_by_beta,
                    test_energies_by_beta,
                    random_energies_by_beta,
                    epoch=ep,
                    out_dir=str(output_dir),
                )

                # 7) Marginal Comparison by Round
                plot_marginal_distribution_comparison_by_round(
                    rbm=rbm,
                    dataset=dataset,
                    round_list=round_list,
                    out_dir=str(output_dir),
                    epoch=ep,
                    device=device,
                    num_samples=samples_per_round_main,
                    burn_in=50,
                    file_prefix="main_rbm_",
                )
                distribution_metrics_history[ep] = metrics_by_round
                dist_metrics_fig = artifact_mgr.path(f"distribution_metrics_history_epoch_{ep}.png")
                plot_distribution_metrics_history(
                    distribution_metrics_history, round_list, str(dist_metrics_fig)
                )
                for local_idx, metrics in enumerate(metrics_by_round or []):
                    if metrics:
                        r_val = round_list[local_idx]
                        experiment_logger.log(
                            phase="main_distribution",
                            epoch=ep,
                            split=f"round_{r_val}",
                            metrics=metrics,
                        )

            # Evaluation phase (no light/heavy diagnostics this cycle).

        # Print the final beta schedule for visibility in logs.
        final_betas = rbm.beta_schedule().detach().cpu().numpy()
        print("\n=== Learned Beta values ===")
        for i, r_ in enumerate(round_list):
            print(f"  round={r_} -> beta_idx={i}, Beta={final_betas[i]:.4f}")

        experiment_logger.close()
        print("[Done]")

        epoch_metrics_history = [epoch_metrics_map[idx] for idx in sorted(epoch_metrics_map)]
        final_epoch_metrics = epoch_metrics_history[-1] if epoch_metrics_history else {}
        return {
            "epochs_requested": epochs_main,
            "epochs_completed": epochs_main,
            "result_dir": str(output_dir),
            "epoch_metrics": epoch_metrics_history,
            "final_epoch_metrics": final_epoch_metrics,
        }

    # =====================================================================================
    # 8. Entry point helper for legacy scripts.
    # =====================================================================================


def run_training(config: Optional[TrainingConfig] = None) -> None:
    """Helper compatible with existing call sites to run training."""
    trainer = Trainer(config)
    trainer.run()


__all__ = ["Trainer", "run_training"]
