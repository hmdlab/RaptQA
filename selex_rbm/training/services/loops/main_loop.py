"""Legacy main training loop helper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM, compute_loss, reconstruction_error
from selex_rbm.training.metrics import (
    compute_activation_sparsity_loss,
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
from selex_rbm.training.reporting import print_distribution_comparison
from selex_rbm.training.run_io import TrainingRunIO
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.utils import format_bytes, log_cuda_memory, memory_debug_enabled, tensor_nbytes


def run_main_training_loop(
    *,
    device: torch.device,
    D: int,
    Q: int,
    hidden_units_factor_E: float,
    hidden_units_factor_G: float,
    beta_reg_lambda: float,
    l1_square_lambda: float,
    l1_lambda: float,
    diversity_lambda: float,
    use_non_negative: bool,
    pretrain_E: bool,
    pretrain_model_E: Optional[MultiTemperatureRBM],
    pretrainE_path: Optional[Path],
    pretrain_G: bool,
    single_rbm_G: Optional[SingleTemperatureRBM],
    pretrainG_path: Optional[Path],
    lr_main: float,
    lr_beta: float,
    train_indices: Sequence[int],
    train_loader,
    train_loader_eval,
    train_weights,
    train_idx_tensor,
    test_loader,
    test_loader_eval,
    test_weights,
    test_idx_tensor,
    gpu_sampling,
    all_onehot,
    all_bidx,
    subset_recycling: bool,
    ds_train,
    ds_test,
    idx_final: int,
    round_list: Sequence[int],
    num_betas: int,
    epochs_main: int,
    cd_steps_main: int,
    batch_size: int,
    use_gpu_sampling: bool,
    use_pcd: bool,
    pct_start: float,
    div_factor: float,
    final_div_factor: float,
    three_phase: bool,
    resume: bool,
    checkpoint_mgr,
    target_active_units: int,
    activation_sparsity_lambda: float,
    round_weight_train: Sequence[float],
    round_weight_test: Sequence[float],
    light_interval_main: int,
    heavy_interval_main: int,
    enable_heavy_logging: bool,
    samples_per_round_main: int,
    samples_for_distribution_main: int,
    data_counts_map_all,
    train_data_counts_map,
    test_data_counts_map,
    dataset,
    artifact_mgr,
    experiment_logger,
    output_dir: Path,
    diagnostics: Optional[DiagnosticsService],
    main_cfg
) -> Optional[Dict[str, Any]]:
            # 6) Instantiate the main MultiTemperatureRBM and load pretrain weights
            # -----------------------------
            if epochs_main <= 0:
                print("[INFO] No main training epochs specified, exiting.")
                experiment_logger.close()
                return
    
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
            ).to(device)
    
            # Copy the pretrained E parameters when available.
            if pretrain_E:
                checkpoint_E = torch.load(pretrainE_path, map_location=device)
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
                checkpoint_G = torch.load(pretrainG_path, map_location=device)
                single_rbm_G.load_state_dict(checkpoint_G["model_state_dict"])
                with torch.no_grad():
                    rbm.U.copy_(single_rbm_G.W)  # G parameters are not beta-scaled.
                    rbm.c_v.copy_(single_rbm_G.b_v)
                    rbm.b_ht.copy_(single_rbm_G.b_h)
                print("[INFO] Copied G parameters from single_rbm_G to MultiTemperatureRBM")
    
            # Optimiser / scheduler mirror the legacy configuration: shared learning
            # rates for E/G parameters and optional beta schedule learning when the
            # schedule exposes diff parameters.
            param_groups = [
                {"params": [rbm.W, rbm.b_v, rbm.b_h], "lr": lr_main},
                {"params": [rbm.U, rbm.c_v, rbm.b_ht], "lr": lr_main},
            ]
            if rbm.beta_schedule.K > 2:
                param_groups.append({"params": rbm.beta_schedule.diff_params, "lr": lr_beta})
    
            optimizer = optim.AdamW(param_groups)
            steps_per_epoch = (len(train_indices) // batch_size) + 1
            total_steps_main = steps_per_epoch * epochs_main
            if rbm.beta_schedule.K > 2:
                max_lr_value: float | List[float] = [lr_main, lr_main, lr_beta]
            else:
                max_lr_value = lr_main
    
            scheduler = OneCycleLR(
                optimizer,
                max_lr=max_lr_value,
                total_steps=total_steps_main,
                pct_start=pct_start,
                anneal_strategy="cos",
                div_factor=div_factor,
                final_div_factor=final_div_factor,
                three_phase=three_phase,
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
            epoch_history_payloads: List[Dict[str, Any]] = []
    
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
                    cats_2d = torch.randint(Q, (chain_count, D), device=device)
                    one_hot_init = F.one_hot(cats_2d, num_classes=Q).float()
                    if memory_debug_enabled():
                        persistent_bytes += tensor_nbytes(one_hot_init)
                    persistent_buffers.append(one_hot_init.view(chain_count, D * Q))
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
            def _unpack_loader_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
                """Normalize DataLoader batches from the weighted subset iterators."""
    
                if isinstance(batch, (tuple, list)):
                    if len(batch) >= 2:
                        return batch[0], batch[1]
                raise ValueError(
                    "Unexpected batch structure from train/test loader; "
                    f"received type={type(batch)!r} len={len(batch) if hasattr(batch, '__len__') else 'unknown'}"
                )
    
            for ep in range(start_epoch, epochs_main):
                print(f"\n== [Epoch {ep}/{epochs_main}] ==")
                start_time = time.time()
                rbm.train()
                sum_loss_ep = 0.0
                count_train_ep = 0
                step_count = 0
                step_sum_time = 0.0
    
                # Training splits into two execution modes:
                #   • CPU loaders stream mini-batches from the host and move them onto the
                #     target device on demand.
                #   • GPU caching reuses alias-sampled indices so batches are formed
                #     directly on the device without host interaction.
                if not use_gpu_sampling:
                    # CPU-backed path: move each batch onto the device on demand.
                    for batch in train_loader_eval:
                        v_batch_cpu, bidx_batch_cpu = _unpack_loader_batch(batch)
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
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)
    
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
    
                            sum_loss_ep += total_batch_loss.item() * B_
                        else:
                            vneg = v_batch.clone()
                            for _ in range(cd_steps_main):
                                vneg, _ = rbm(vneg, bidx_batch)
                            loss_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)
    
                        # Activation sparsity loss (applied only on the final round).
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)
    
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
                                (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)
    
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
                                    train_loader_for_fe,
                                    device,
                                    max_samples_per_beta=samples_for_distribution_main,
                                )
                                test_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                                    rbm,
                                    test_loader_for_fe,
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
                            # scheduler.step(metrics=total_batch_loss)
                            sum_loss_ep += total_batch_loss.item() * batch_size
                        else:
                            vneg = v_batch.clone()
                            for _ in range(cd_steps_main):
                                vneg, _ = rbm(vneg, bidx_batch)
                            loss_val, _, _ = compute_loss(rbm, v_batch, bidx_batch, vneg, bidx_batch)
                            # Activation sparsity loss (applied only on the final round).
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)
    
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
                            v_batch_cpu, bidx_batch_cpu = _unpack_loader_batch(batch)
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
                            v_batch_cpu, bidx_batch_cpu = _unpack_loader_batch(batch)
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
                            v_batch_cpu, bidx_batch_cpu = _unpack_loader_batch(batch)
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
                        train_onehot_eval = dataset.onehot_cpu.to(device)
                        train_bidx_eval = dataset.bidx_cpu.to(device)
                        test_onehot_eval = dataset.onehot_cpu.to(device)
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
    
                    epoch_payload = {
                        "epoch_index": ep,
                        "loss_estimate": avg_train_loss,
                        "train_loss": avg_train_loss,
                        "train_recon": avg_recon_train,
                        "train_pseudo_likelihood": overall_pl_train,
                        "test_loss": avg_test_loss,
                        "test_recon": avg_recon_test,
                        "test_pseudo_likelihood": overall_pl_test,
                    }
                    epoch_history_payloads.append(epoch_payload)
                    if diagnostics is not None:
                        diagnostics.log_epoch(ep, epoch_payload)
    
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
                    cur_w_mean = rbm.W.data.abs().mean().item()
                    cur_bv_mean = rbm.b_v.data.abs().mean().item()
                    cur_bh_mean = rbm.b_h.data.abs().mean().item()
                    cur_u_mean = rbm.U.data.abs().mean().item()
                    cur_cv_mean = rbm.c_v.data.abs().mean().item()
                    cur_bht_mean = rbm.b_ht.data.abs().mean().item()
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
                        train_loader_for_fe,
                        device,
                        max_samples_per_beta=samples_for_distribution_main,
                    )
                    test_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                        rbm,
                        test_loader_for_fe,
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
    
            summary = {
                "epochs_requested": epochs_main,
                "epochs_completed": len(epoch_history_payloads),
                "epoch_metrics": epoch_history_payloads,
                "final_epoch_metrics": epoch_history_payloads[-1] if epoch_history_payloads else None,
                "result_dir": str(output_dir),
            }
            if diagnostics is not None:
                diagnostics.finish_run(summary)
    
            experiment_logger.close()
            print("[Done]")
            return summary
    


__all__ = ['run_main_training_loop']
