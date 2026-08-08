"""Legacy pretrain loop helper extracted for reuse."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    compute_loss,
    reconstruction_error_single,
    single_beta_cd_loss,
    compute_pseudo_likelihood_incr_single,
)
from selex_rbm.serialization import load_tensor_payload
from selex_rbm.training.metrics import (
    compute_beta_metrics,
    compute_free_energy_for_loader_by_beta_subset,
    compute_free_energy_for_loader_singleRBM,
    compute_free_energy_for_random_data_by_beta,
    compute_free_energy_for_random_data_singleRBM,
)
from selex_rbm.training.plots import (
    plot_distribution_metrics_history,
    plot_free_energy_histogram_by_beta,
    plot_free_energy_histogram_singleBeta,
    plot_training_history,
)
from selex_rbm.training.reporting import (
    print_distribution_comparison,
    print_distribution_comparison_singleBeta,
)
from selex_rbm.utils import format_bytes, log_cuda_memory, memory_debug_enabled, tensor_nbytes


def _tensor_to_dict(tensor: torch.Tensor, dataset: RnaSeqBetaDataset) -> Dict[str, float]:
    return {
        dataset.id_to_seq[idx]: float(tensor[idx].item())
        for idx in range(tensor.size(0))
        if tensor[idx].item() > 0
    }


def _pretrain_evaluation_single_rbm(
    *,
    rbm: SingleTemperatureRBM,
    epoch: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    train_data_counts_map: torch.Tensor,
    test_data_counts_map: torch.Tensor,
    round_list: Sequence[int],
    data_counts_map_all: torch.Tensor,
    dataset: RnaSeqBetaDataset,
    out_dir: Path,
    device: torch.device,
    idx_final: int,
    r_first: int,
    r_final: int,
    flag: str,
    top_n: int = 100,
    num_samples: int = 1000,
) -> List[Dict[str, float]]:
    """Run expensive SingleTemperatureRBM diagnostics for the pretrain phases."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # Free-energy histograms for train/test/random baselines.
    train_energies = compute_free_energy_for_loader_singleRBM(
        rbm, train_loader, device=device, max_samples=1000
    )
    test_energies = compute_free_energy_for_loader_singleRBM(
        rbm, test_loader, device=device, max_samples=1000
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

    # Distribution comparison for the targeted round.
    target_round = r_final if flag == "E" else r_first
    round_idx = dataset.round_to_idx[target_round]
    data_dicts = [_tensor_to_dict(data_counts_map_all[round_idx], dataset)]
    train_dicts = [_tensor_to_dict(train_data_counts_map[round_idx], dataset)]
    test_dicts = [_tensor_to_dict(test_data_counts_map[round_idx], dataset)]

    suffix = "E" if flag == "E" else "G"
    out_txt = out_dir / f"single_distribution_comparison_{suffix}_epoch_{epoch}.txt"
    metrics = print_distribution_comparison_singleBeta(
        rbm=rbm,
        round_list=[target_round],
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


def run_pretrain_phases(
    *,
    device: torch.device,
    dataset: RnaSeqBetaDataset,
    D: int,
    Q: int,
    round_list: Sequence[int],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    train_seqs: Sequence[str],
    test_seqs: Sequence[str],
    hidden_units_factor_G: float,
    hidden_units_factor_E: float,
    l1_square_lambda: float,
    l1_lambda: float,
    diversity_lambda: float,
    use_non_negative: bool,
    pretrain_G: bool,
    pretrain_E: bool,
    should_train_preG: bool,
    should_train_preE: bool,
    epochs_pre_G: int,
    epochs_pre_E: int,
    lr_preG: float,
    lr_preE: float,
    cd_k_pre: int,
    samples_for_pretrain: int,
    light_interval_preG: int,
    heavy_interval_preG: int,
    light_interval_preE: int,
    heavy_interval_preE: int,
    load_pretrain_G_from: Optional[str],
    load_pretrain_E_from: Optional[str],
    artifact_mgr,
    experiment_logger,
    data_counts_map_all: torch.Tensor,
    train_data_counts_map: torch.Tensor,
    test_data_counts_map: torch.Tensor,
    ds_train,
    ds_test,
    idx_final: int,
    r_first: int,
    r_final: int,
    first_top_indices_train: Sequence[int],
    loader_first_top_train_G,
    loader_first_top_test_G,
    loader_final_top_train_E,
    loader_final_top_test_E,
    pre_cfg,
    num_betas: int,
    batch_size: int,
    enable_heavy_logging: bool,
) -> Tuple[
    Optional[SingleTemperatureRBM], Optional[Path], Optional[MultiTemperatureRBM], Optional[Path]
]:
    """Run legacy G/E pretrain phases and return artefacts for the main loop."""

    single_rbm_G: Optional[SingleTemperatureRBM] = None
    pretrainG_path: Optional[Path] = None
    pretrain_model_E: Optional[MultiTemperatureRBM] = None
    pretrainE_path: Optional[Path] = None

    onehot_all, _bidx_all, _seqid_all = dataset.to_gpu_tensors(device)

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
            loader_subset: DataLoader,
            cd_k: int = 1,
        ) -> Tuple[float, float, float]:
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
                    loss_val_ = single_beta_cd_loss(rbm, v_batch, cd_k=cd_k).item()
                    sum_loss_ += loss_val_ * B_
                    r_err = reconstruction_error_single(rbm, v_batch).detach().cpu().item()
                    sum_recon_ += r_err * B_
                    pl_val = (
                        compute_pseudo_likelihood_incr_single(rbm, v_batch, single_random_site=True)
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

        train_idx_tensor_G = torch.tensor(first_top_indices_train, dtype=torch.long, device=device)
        if train_idx_tensor_G.numel() > 0:
            train_weights_G = torch.tensor(
                [dataset.get_full_record(i)[2] for i in first_top_indices_train],
                dtype=torch.float32,
                device=device,
            )
            sample_probs_G = train_weights_G / train_weights_G.sum()
        else:
            train_weights_G = torch.tensor([], dtype=torch.float32, device=device)
            sample_probs_G = torch.tensor([], dtype=torch.float32, device=device)

        pretrainG_dir = artifact_mgr.subdir("pretrainG")
        ep_list_preG: List[int] = []
        tr_loss_list_preG: List[float] = []
        te_loss_list_preG: List[float] = []
        tr_recon_list_preG: List[float] = []
        te_recon_list_preG: List[float] = []
        tr_pl_list_preG: List[float] = []
        te_pl_list_preG: List[float] = []
        dist_metrics_history_G: Dict[int, List[Dict[str, float]]] = {}

        if should_train_preG and train_idx_tensor_G.numel() > 0:
            N_train_G = train_idx_tensor_G.size(0)
            steps_per_ep = (N_train_G + batch_size - 1) // batch_size
            for ep in range(epochs_pre_G):
                single_rbm_G.train()
                sum_loss = 0.0
                for _ in range(steps_per_ep):
                    idx_in_subset = torch.multinomial(sample_probs_G, batch_size, replacement=True)
                    batch_idx = train_idx_tensor_G[idx_in_subset]
                    v_batch = onehot_all[batch_idx]
                    optimizer_pre_G.zero_grad()
                    loss_ = single_beta_cd_loss(single_rbm_G, v_batch, cd_k=cd_k_pre)
                    loss_.backward()
                    optimizer_pre_G.step()
                    sum_loss += loss_.item() * v_batch.size(0)

                avg_loss_train = sum_loss / max(N_train_G, 1)
                print(f"[Pretrain-G Ep={ep}/{epochs_pre_G}] lossTrain={avg_loss_train:.4f}")
                experiment_logger.log(
                    phase="pretrain_g",
                    epoch=ep,
                    split="train",
                    metrics={"loss_epoch": avg_loss_train},
                )

                if (
                    ((ep % light_interval_preG == 0) or (ep == epochs_pre_G - 1))
                    and loader_first_top_train_G is not None
                    and loader_first_top_test_G is not None
                ):
                    tr_loss, tr_recon, tr_pl = compute_single_rbm_metrics(
                        single_rbm_G, loader_first_top_train_G, cd_k_pre
                    )
                    te_loss, te_recon, te_pl = compute_single_rbm_metrics(
                        single_rbm_G, loader_first_top_test_G, cd_k_pre
                    )
                    experiment_logger.log(
                        phase="pretrain_g",
                        epoch=ep,
                        split="train",
                        metrics={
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
                    plot_training_history(
                        epoch_list=ep_list_preG,
                        train_loss_list=tr_loss_list_preG,
                        test_loss_list=te_loss_list_preG,
                        train_recon_list=tr_recon_list_preG,
                        test_recon_list=te_recon_list_preG,
                        train_pl_list=tr_pl_list_preG,
                        test_pl_list=te_pl_list_preG,
                        out_path=str(
                            artifact_mgr.path("pretrainG", f"pretrainG_history_epoch_{ep}.png")
                        ),
                    )

                if (
                    enable_heavy_logging
                    and ds_train is not None
                    and ds_test is not None
                    and ((ep % heavy_interval_preG == 0) or (ep == epochs_pre_G - 1))
                ):
                    metrics_G = _pretrain_evaluation_single_rbm(
                        rbm=single_rbm_G,
                        epoch=ep,
                        train_loader=DataLoader(
                            ds_train, batch_size=batch_size, shuffle=False, drop_last=False
                        ),
                        test_loader=DataLoader(
                            ds_test, batch_size=batch_size, shuffle=False, drop_last=False
                        ),
                        train_data_counts_map=train_data_counts_map,
                        test_data_counts_map=test_data_counts_map,
                        round_list=round_list,
                        data_counts_map_all=data_counts_map_all,
                        dataset=dataset,
                        out_dir=pretrainG_dir,
                        device=device,
                        idx_final=idx_final,
                        r_first=r_first,
                        r_final=r_final,
                        flag="G",
                        top_n=100,
                        num_samples=samples_for_pretrain,
                    )
                    dist_metrics_history_G[ep] = metrics_G
                    plot_distribution_metrics_history(
                        distribution_metrics_history=dist_metrics_history_G,
                        round_list=[r_first],
                        out_path=str(
                            artifact_mgr.path("pretrainG", f"dist_metrics_history_G_epoch_{ep}.png")
                        ),
                    )
                    for metric_entry in metrics_G or []:
                        experiment_logger.log(
                            phase="pretrain_g_distribution",
                            epoch=ep,
                            split=f"round_{r_first}",
                            metrics=metric_entry,
                        )

        pretrainG_path = artifact_mgr.path("pretrainG", "pretrained_single_rbm_G.pth")
        if should_train_preG and single_rbm_G is not None:
            torch.save({"model_state_dict": single_rbm_G.state_dict()}, str(pretrainG_path))
            print(f"[INFO] saved single_rbm_G => {pretrainG_path}")
        elif load_pretrain_G_from:
            src = Path(load_pretrain_G_from)
            if src.exists() and src.resolve() != pretrainG_path.resolve():
                shutil.copy2(src, pretrainG_path)
                print(f"[INFO] Copied single_rbm_G from {src}")
        elif single_rbm_G is not None:
            torch.save({"model_state_dict": single_rbm_G.state_dict()}, str(pretrainG_path))
    elif load_pretrain_G_from:
        pretrainG_path = artifact_mgr.path("pretrainG", "pretrained_single_rbm_G.pth")
        src = Path(load_pretrain_G_from)
        if src.exists() and src.resolve() != pretrainG_path.resolve():
            shutil.copy2(src, pretrainG_path)
            print(f"[INFO] Loaded single_rbm_G from {src}")

    if pretrain_E:
        pretrainE_dir = artifact_mgr.subdir("pretrainE")
        train_indices_E = [i for i in train_indices if dataset.get_full_record(i)[1] == idx_final]
        train_idx_tensor_E = torch.tensor(train_indices_E, dtype=torch.long, device=device)
        train_weights_E = torch.tensor(
            [dataset.get_full_record(i)[2] for i in train_indices_E],
            dtype=torch.float32,
            device=device,
        )
        cumw_E = (
            train_weights_E.cumsum(dim=0)
            if train_weights_E.numel() > 0
            else torch.tensor([], device=device)
        )
        total_w_E = cumw_E[-1] if cumw_E.numel() > 0 else torch.tensor(1.0, device=device)
        if memory_debug_enabled():
            extra = (
                f"train_idx_tensor_E={format_bytes(tensor_nbytes(train_idx_tensor_E))} "
                f"(len={train_idx_tensor_E.numel()}), "
                f"train_weights_E={format_bytes(tensor_nbytes(train_weights_E))}"
            )
            log_cuda_memory("pretrainE:indices_weights", device, extra=extra)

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
        ).to(device)
        if pretrain_model_E.beta_schedule.K > 2:
            pretrain_model_E.beta_schedule.diff_params.requires_grad_(False)

        if pretrain_G and pretrainG_path is not None:
            checkpoint_G = load_tensor_payload(pretrainG_path, map_location=device)
            state_dict_G = checkpoint_G.get("model_state_dict", checkpoint_G)
            if single_rbm_G is None:
                single_rbm_G = SingleTemperatureRBM(
                    D,
                    Q,
                    int(D * hidden_units_factor_G),
                    l1_square_lambda=l1_square_lambda,
                    l1_lambda=l1_lambda,
                )
            single_rbm_G.load_state_dict(state_dict_G)
            with torch.no_grad():
                pretrain_model_E.U.copy_(single_rbm_G.W)
                pretrain_model_E.c_v.copy_(single_rbm_G.b_v)
                pretrain_model_E.b_ht.copy_(single_rbm_G.b_h)
        else:
            with torch.no_grad():
                pretrain_model_E.U.zero_()
                pretrain_model_E.c_v.zero_()
                pretrain_model_E.b_ht.zero_()

        for param in (pretrain_model_E.U, pretrain_model_E.c_v, pretrain_model_E.b_ht):
            param.requires_grad = False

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

        optimizer_pre_E = optim.AdamW(
            [pretrain_model_E.W, pretrain_model_E.b_v, pretrain_model_E.b_h],
            lr=lr_preE,
        )

        ep_list_preE: List[int] = []
        tr_loss_list_preE: List[float] = []
        te_loss_list_preE: List[float] = []
        tr_recon_list_preE: List[float] = []
        te_recon_list_preE: List[float] = []
        tr_pl_list_preE: List[float] = []
        te_pl_list_preE: List[float] = []
        dist_metrics_history_E: Dict[int, List[Dict[str, float]]] = {}

        if should_train_preE and train_idx_tensor_E.numel() > 0:
            steps_per_ep = (train_idx_tensor_E.numel() + batch_size - 1) // batch_size
            for ep in range(epochs_pre_E):
                pretrain_model_E.train()
                sum_loss = 0.0
                cnt = 0
                for step_idx in range(steps_per_ep):
                    if cumw_E.numel() > 0:
                        rand_vals = torch.rand(batch_size, device=device) * total_w_E
                        sel = torch.searchsorted(cumw_E, rand_vals)
                        sel = torch.clamp(sel, max=train_idx_tensor_E.numel() - 1)
                        batch_idx = train_idx_tensor_E[sel]
                    else:
                        batch_idx = train_idx_tensor_E

                    v_batch = onehot_all[batch_idx]
                    bidx_tensor = torch.full(
                        (v_batch.size(0),), idx_final, device=device, dtype=torch.long
                    )
                    optimizer_pre_E.zero_grad()
                    vneg, _ = pretrain_model_E(v_batch, bidx_tensor)
                    loss_val, _, _ = compute_loss(
                        pretrain_model_E, v_batch, bidx_tensor, vneg, bidx_tensor
                    )
                    loss_val.backward()
                    optimizer_pre_E.step()

                    sum_loss += loss_val.item() * v_batch.size(0)
                    cnt += v_batch.size(0)

                avg_loss = sum_loss / max(cnt, 1)
                print(f"[Pretrain-E Ep={ep}/{epochs_pre_E}] avg_loss={avg_loss:.4f}")
                experiment_logger.log(
                    phase="pretrain_e",
                    epoch=ep,
                    split="train",
                    metrics={"loss_epoch": avg_loss},
                )

                if (
                    ((ep % light_interval_preE == 0) or (ep == epochs_pre_E - 1))
                    and loader_final_top_train_E is not None
                    and loader_final_top_test_E is not None
                ):
                    tr_loss, tr_recon, tr_pl = compute_beta_metrics(
                        pretrain_model_E,
                        loader_final_top_train_E,
                        device,
                        idx_final,
                        cd_k_pre,
                        pl_chunk_size=pre_cfg.pseudo_likelihood_chunk_size,
                    )
                    te_loss, te_recon, te_pl = compute_beta_metrics(
                        pretrain_model_E,
                        loader_final_top_test_E,
                        device,
                        idx_final,
                        cd_k_pre,
                        pl_chunk_size=pre_cfg.pseudo_likelihood_chunk_size,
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
                    ep_list_preE.append(ep)
                    tr_loss_list_preE.append(tr_loss)
                    te_loss_list_preE.append(te_loss)
                    tr_recon_list_preE.append(tr_recon)
                    te_recon_list_preE.append(te_recon)
                    tr_pl_list_preE.append(tr_pl)
                    te_pl_list_preE.append(te_pl)
                    plot_training_history(
                        epoch_list=ep_list_preE,
                        train_loss_list=tr_loss_list_preE,
                        test_loss_list=te_loss_list_preE,
                        train_recon_list=tr_recon_list_preE,
                        test_recon_list=te_recon_list_preE,
                        train_pl_list=tr_pl_list_preE,
                        test_pl_list=te_pl_list_preE,
                        out_path=str(
                            artifact_mgr.path("pretrainE", f"pretrainE_history_epoch_{ep}.png")
                        ),
                    )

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

        pretrainE_path = artifact_mgr.path("pretrainE", "pretrained_E_in_MultiTemperatureRBM.pth")
        if should_train_preE and pretrain_model_E is not None:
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
            src = Path(load_pretrain_E_from)
            if src.exists() and src.resolve() != pretrainE_path.resolve():
                shutil.copy2(src, pretrainE_path)
        elif pretrain_model_E is not None:
            torch.save({"model_state_dict": pretrain_model_E.state_dict()}, str(pretrainE_path))
    elif load_pretrain_E_from:
        pretrainE_path = artifact_mgr.path("pretrainE", "pretrained_E_in_MultiTemperatureRBM.pth")
        src = Path(load_pretrain_E_from)
        if src.exists() and src.resolve() != pretrainE_path.resolve():
            shutil.copy2(src, pretrainE_path)

    return single_rbm_G, pretrainG_path, pretrain_model_E, pretrainE_path


__all__ = ["run_pretrain_phases"]
