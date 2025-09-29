"""
Training engine for SELEX RBM
===============================

Historically the end-to-end training flow lived in a single monolithic script.
This module keeps a single orchestrator class (`Trainer`) so the CLIs and smoke
suite still have one entry point, while the heavy lifting is delegated to the
refactored training submodules (config resolution, sampling, metrics, plotting,
checkpointing, …).

The code is intentionally explicit rather than clever: each stage mirrors the
legacy sequence of steps (dataset prep → optional pretrain passes → main
training loop → artifact/logging fan-out). Comments are documented at a fairly
high level to make the orchestration readable while Phase 3 work further breaks
the engine apart.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    compute_loss,
    compute_pseudo_likelihood_incr_single,
    reconstruction_error,
    reconstruction_error_single,
    single_beta_cd_loss,
)
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.metrics import (
    compute_activation_sparsity_loss,
    compute_beta_metrics,
    compute_free_energy_for_loader_by_beta_subset,
    compute_free_energy_for_random_data_by_beta,
    compute_round_wise_recon_and_pl,
    compute_timing_memory,
)
from selex_rbm.training.plots import (
    plot_beta_history,
    plot_distribution_metrics_history,
    plot_free_energy_histogram_by_beta,
    plot_marginal_distribution_comparison_by_round,
    plot_rbm_params_stats,
    plot_round_wise_metrics_history,
    plot_training_history,
)
from selex_rbm.training.reporting import (
    print_distribution_comparison,
)
from selex_rbm.training.sampling import create_weighted_subset_loader
from selex_rbm.training.run_io import TrainingRunIO
from selex_rbm.training.services import (
    DatasetArtifacts,
    SamplerArtifacts,
    TrainingServicesContext,
    run_trainer_with_services,
)
from selex_rbm.training.services.loops import (
    ensure_dataset_artifacts,
    ensure_sampler_artifacts,
    ensure_services_context,
    ensure_training_run_io,
    run_main_training_loop,
    run_pretrain_phases,
)
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    VRAMGuardConfig,
    VRAMResourceGuard,
)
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

        # A rough outline of the flow handled below:
        #   1. Resolve runtime/device/data configuration and initialise RNG.
        #   2. Materialise dataset + train/test split and staging DataLoaders.
        #   3. Build weighted samplers / lookup tensors used by both pretrain and
        #      main training loops (incl. GPU caches when requested).
        #   4. Optionally perform the SingleTemperature (`G`) and MultiTemperature (`E`) pretrain
        #      phases, logging diagnostics and persisting intermediate artefacts.
        #   5. Run the main MultiTemperatureRBM training loop with periodic "light"
        #      (cheap) and "heavy" (expensive) evaluation passes.
        #   6. Persist checkpoints, plots, tables, and console summaries for each
        #      milestone so downstream analysis scripts observe the same outputs
        #      as the legacy pipeline.
        self._run_legacy()

    def run_with_services(
        self,
        *,
        services_context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
        run_io: TrainingRunIO,
        diagnostics: DiagnosticsService,
    ) -> None:
        """Execute the legacy training loop using prebuilt service components."""

        return self._run_legacy(
            services_context=services_context,
            dataset_artifacts=dataset_artifacts,
            sampler_artifacts=sampler_artifacts,
            run_io=run_io,
            diagnostics=diagnostics,
        )

    def _run_legacy(
        self,
        *,
        services_context: Optional[TrainingServicesContext] = None,
        dataset_artifacts: Optional[DatasetArtifacts] = None,
        sampler_artifacts: Optional[SamplerArtifacts] = None,
        run_io: Optional[TrainingRunIO] = None,
        diagnostics: Optional[DiagnosticsService] = None,
    ) -> None:
        cfg = self.config
        runtime_cfg = cfg.runtime
        data_cfg = cfg.data
        pre_cfg = cfg.pretrain
        main_cfg = cfg.main

        init_seed(runtime_cfg.seed)

        data_dir = data_cfg.data_dir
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
        use_gpu_sampling = main_cfg.use_gpu_sampling

        resume = runtime_cfg.resume

        # -----------------------------------
        # 2) Dataset materialisation
        # -----------------------------------
        services_context = ensure_services_context(
            self.config,
            device,
            existing=services_context,
        )

        dataset_ctx = ensure_dataset_artifacts(
            self.config,
            services_context,
            existing=dataset_artifacts,
        )
        dataset = dataset_ctx.dataset
        D = dataset_ctx.D
        Q = dataset_ctx.Q
        num_betas = dataset_ctx.num_betas
        round_list = list(dataset_ctx.round_list)
        train_indices = dataset_ctx.train_indices
        test_indices = dataset_ctx.test_indices
        train_seqs = dataset_ctx.train_sequences
        test_seqs = dataset_ctx.test_sequences

        sampler_ctx = ensure_sampler_artifacts(
            self.config,
            services_context,
            dataset_ctx,
            existing=sampler_artifacts,
        )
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
                fallback=str(runtime_guard_cfg.fallback),
                chunk_candidates=tuple(runtime_guard_cfg.chunk_candidates)
                if runtime_guard_cfg.chunk_candidates
                else None,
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
        counts_metadata = counts_bundle.metadata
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

        # ---------------------------------------------------------------
        # 5) Establish output directory and supporting managers
        # ---------------------------------------------------------------
        # Derive the legacy-compatible directory name (many downstream scripts
        # rely on the exact format). The string intentionally mirrors the
        # historical naming scheme so that regression comparisons remain valid.
        param_str = (
            f"lrMain{lr_main}_lrBeta{lr_beta}"
            f"_l1sq{l1_square_lambda}_betaReg{beta_reg_lambda}"
            # f"_div{diversity_lambda}_nonNeg{use_non_negative}"
            # f"_actSparse{activation_sparsity_lambda}_actTarget{target_active_units}"
        )
        if pretrain_E or pretrain_G:
            pretrain_info_str = (
                f"_lrE{lr_preE}_lrG{lr_preG}"
                f"_useE{pretrain_E}_useG{pretrain_G}_Npre{N_top_pretrain}"
                f"_epE{epochs_pre_E}_epG_{epochs_pre_G}_cdPre{cd_k_pre}"
            )
            param_str += pretrain_info_str

        param_str += f"_epMain{epochs_main}_usePCD{use_pcd}_hE{hidden_units_factor_E}_hG{hidden_units_factor_G}_batch{batch_size}"
        param_str += f"_pctStart{pct_start}_divFactor{div_factor}_finalDiv{final_div_factor}_threePhase{three_phase}"

        output_dir = Path(data_dir) / f"Result_{param_str}"
        run_io = ensure_training_run_io(cfg, output_dir, existing=run_io)
        output_dir = Path(run_io.output_dir)
        artifact_mgr = run_io.artifact_manager
        checkpoint_mgr = run_io.checkpoint_manager
        experiment_logger = run_io.experiment_logger

        # -----------------------------
        first_top_indices_train_safe = locals().get("first_top_indices_train", [])
        loader_first_top_train_G_safe = locals().get("loader_first_top_train_G")
        loader_first_top_test_G_safe = locals().get("loader_first_top_test_G")
        loader_final_top_train_E_safe = locals().get("loader_final_top_train_E")
        loader_final_top_test_E_safe = locals().get("loader_final_top_test_E")
        single_rbm_G, pretrainG_path, pretrain_model_E, pretrainE_path = run_pretrain_phases(
            device=device,
            dataset=dataset,
            D=D,
            Q=Q,
            round_list=round_list,
            train_indices=train_indices,
            test_indices=test_indices,
            train_seqs=train_seqs,
            test_seqs=test_seqs,
            hidden_units_factor_G=hidden_units_factor_G,
            hidden_units_factor_E=hidden_units_factor_E,
            l1_square_lambda=l1_square_lambda,
            l1_lambda=l1_lambda,
            diversity_lambda=diversity_lambda,
            use_non_negative=use_non_negative,
            pretrain_G=pretrain_G,
            pretrain_E=pretrain_E,
            should_train_preG=should_train_preG,
            should_train_preE=should_train_preE,
            epochs_pre_G=epochs_pre_G,
            epochs_pre_E=epochs_pre_E,
            lr_preG=lr_preG,
            lr_preE=lr_preE,
            cd_k_pre=cd_k_pre,
            samples_for_pretrain=samples_for_pretrain,
            light_interval_preG=light_interval_preG,
            heavy_interval_preG=heavy_interval_preG,
            light_interval_preE=light_interval_preE,
            heavy_interval_preE=heavy_interval_preE,
            load_pretrain_G_from=load_pretrain_G_from,
            load_pretrain_E_from=load_pretrain_E_from,
            artifact_mgr=artifact_mgr,
            experiment_logger=experiment_logger,
            data_counts_map_all=data_counts_map_all,
            train_data_counts_map=train_data_counts_map,
            test_data_counts_map=test_data_counts_map,
            ds_train=ds_train,
            ds_test=ds_test,
            idx_final=idx_final,
            r_first=r_first,
            r_final=r_final,
            first_top_indices_train=first_top_indices_train_safe,
            loader_first_top_train_G=loader_first_top_train_G_safe,
            loader_first_top_test_G=loader_first_top_test_G_safe,
            loader_final_top_train_E=loader_final_top_train_E_safe,
            loader_final_top_test_E=loader_final_top_test_E_safe,
            pre_cfg=pre_cfg,
            num_betas=num_betas,
            batch_size=batch_size,
            enable_heavy_logging=enable_heavy_logging,
        )
        pretrain_model_E_for_main = pretrain_model_E if pretrain_E else None
        pretrainE_path_for_main = pretrainE_path if pretrain_E else None
        single_rbm_G_for_main = single_rbm_G if pretrain_G else None
        pretrainG_path_for_main = pretrainG_path if pretrain_G else None
        summary = run_main_training_loop(
            device=device,
            D=D,
            Q=Q,
            hidden_units_factor_E=hidden_units_factor_E,
            hidden_units_factor_G=hidden_units_factor_G,
            beta_reg_lambda=beta_reg_lambda,
            l1_square_lambda=l1_square_lambda,
            l1_lambda=l1_lambda,
            diversity_lambda=diversity_lambda,
            use_non_negative=use_non_negative,
            pretrain_E=pretrain_E,
            pretrain_model_E=pretrain_model_E_for_main,
            pretrainE_path=pretrainE_path_for_main,
            pretrain_G=pretrain_G,
            single_rbm_G=single_rbm_G_for_main,
            pretrainG_path=pretrainG_path_for_main,
            lr_main=lr_main,
            lr_beta=lr_beta,
            train_indices=train_indices,
            train_loader=train_loader,
            train_loader_eval=train_loader_eval,
            train_weights=train_weights,
            train_idx_tensor=train_idx_tensor,
            test_loader=test_loader,
            test_loader_eval=test_loader_eval,
            test_weights=test_weights,
            test_idx_tensor=test_idx_tensor,
            gpu_sampling=gpu_sampling,
            all_onehot=all_onehot,
            all_bidx=all_bidx,
            subset_recycling=subset_recycling,
            ds_train=ds_train,
            ds_test=ds_test,
            idx_final=idx_final,
            round_list=round_list,
            num_betas=num_betas,
            epochs_main=epochs_main,
            cd_steps_main=cd_steps_main,
            batch_size=batch_size,
            use_gpu_sampling=use_gpu_sampling,
            use_pcd=use_pcd,
            pct_start=pct_start,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            three_phase=three_phase,
            resume=resume,
            checkpoint_mgr=checkpoint_mgr,
            target_active_units=target_active_units,
            activation_sparsity_lambda=activation_sparsity_lambda,
            round_weight_train=round_weight_train,
            round_weight_test=round_weight_test,
            light_interval_main=light_interval_main,
            heavy_interval_main=heavy_interval_main,
            enable_heavy_logging=enable_heavy_logging,
            samples_per_round_main=samples_per_round_main,
            samples_for_distribution_main=samples_for_distribution_main,
            data_counts_map_all=data_counts_map_all,
            train_data_counts_map=train_data_counts_map,
            test_data_counts_map=test_data_counts_map,
            dataset=dataset,
            artifact_mgr=artifact_mgr,
            experiment_logger=experiment_logger,
            output_dir=output_dir,
            diagnostics=diagnostics,
            main_cfg=main_cfg,
        )
        return summary



def run_training(config: Optional[TrainingConfig] = None) -> None:
    """Helper compatible with existing call sites to run training."""
    trainer = Trainer(config)
    trainer.run()


__all__ = ["Trainer", "run_training"]
