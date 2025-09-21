"""Training engine encapsulating the legacy SELEX RBM pipeline."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib

matplotlib.use("Agg")  # 画像ファイル保存のため
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from selex_rbm.config import (
    DataConfig,
    MainTrainingConfig,
    PretrainConfig,
    RuntimeConfig,
    TrainingConfig,
)
from selex_rbm.data import (
    RnaSeqBetaDataset,
    SeqSubset,
    prepare_train_test_split,
    build_data_counts_map_gpu,
)
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.checkpointing import CheckpointManager
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.metadata import persist_run_metadata
from selex_rbm.training.sampling import (
    create_weighted_subset_loader,
    prepare_sampling_resources,
)
from selex_rbm.models import (
    BetaPottsRBM,
    SingleBetaRBM,
    compute_loss,
    compute_pseudo_likelihood_incr,
    compute_pseudo_likelihood_incr_single,
    onehot_to_rna_seq,
    reconstruction_error,
    reconstruction_error_single,
    sample_from_rbm,
    sample_from_single_rbm,
    single_beta_cd_loss,
)
from selex_rbm.training.metrics import (
    compute_beta_metrics,
    compute_distribution_metrics,
    compute_free_energy_for_loader_by_beta_subset,
    compute_free_energy_for_random_data_by_beta,
    compute_nucleotide_marginal_weighted,
    compute_round_wise_recon_and_pl,
    compute_timing_memory,
)
from selex_rbm.training.plots import (
    plot_beta_history,
    plot_distribution_metrics_history,
    plot_free_energy_histogram_by_beta,
    plot_free_energy_histogram_singleBeta,
    plot_marginal_distribution_comparison,
    plot_marginal_distribution_comparison_by_round,
    plot_rbm_params_stats,
    plot_round_wise_metrics_history,
    plot_training_history,
)
from selex_rbm.training.reporting import (
    print_distribution_comparison,
    print_distribution_comparison_singleBeta,
)
from selex_rbm.utils import init_seed, pick_free_gpu


# =====================================================================================
# 0. グローバル設定：torch の再現性とデバイス設定
# =====================================================================================


# =====================================================================================
# 7. train/test 分割ロジック (ファイル保存/読み込み)
# =====================================================================================


class Trainer:
    """Encapsulates the legacy training workflow for re-use."""

    def __init__(self, config: Optional[TrainingConfig] = None) -> None:
        self.config = resolve_training_config(config)

    def run(self) -> None:
        """メイン学習フローを実行する。"""

        cfg = self.config
        runtime_cfg = cfg.runtime
        data_cfg = cfg.data
        pre_cfg = cfg.pretrain
        main_cfg = cfg.main

        init_seed(runtime_cfg.seed)

        data_dir = data_cfg.data_dir
        split_file = data_cfg.split_file

        device_str = runtime_cfg.device or pick_free_gpu()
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

        epochs_main = main_cfg.epochs
        cd_steps_main = main_cfg.cd_steps
        lr_main = main_cfg.lr_main
        lr_beta = main_cfg.lr_beta
        use_pcd = main_cfg.use_pcd
        reg_lambda = main_cfg.reg_lambda
        beta_reg_lambda = main_cfg.beta_reg_lambda
        l1_lambda = main_cfg.l1_lambda
        activation_sparsity_lambda = main_cfg.activation_sparsity_lambda
        target_active_units = main_cfg.target_active_units
        diversity_lambda = main_cfg.diversity_lambda
        use_non_negative = main_cfg.use_non_negative
        batch_size = main_cfg.batch_size
        light_interval_main = main_cfg.light_interval
        heavy_interval_main = main_cfg.heavy_interval
        samples_per_round_main = main_cfg.samples_per_round
        samples_for_distribution_main = main_cfg.samples_for_distribution
        pct_start = main_cfg.pct_start
        div_factor = main_cfg.div_factor
        final_div_factor = main_cfg.final_div_factor
        three_phase = main_cfg.three_phase
        use_gpu_sampling = main_cfg.use_gpu_sampling

        resume = runtime_cfg.resume

        # -----------------------------------
        # 2) データセット読み込み
        # -----------------------------------
        dataset = RnaSeqBetaDataset(data_dir)
        D = dataset.get_mode_length()
        Q = 4
        num_betas = dataset.get_num_betas()
        round_list = dataset.get_rounds_sorted()
        print(f"[INFO] round_list={round_list}, num_betas={num_betas}")

        # A) train/test 分割 (seq_strベース)
        train_seqs, test_seqs, split_metadata = prepare_train_test_split(
            dataset=dataset,
            split_file=split_file,
            test_fraction=data_cfg.test_fraction,
            random_seed=data_cfg.split_seed,
        )
        if split_metadata:
            print(
                f"[INFO] Split metadata -> seed={split_metadata.seed}, created_at={split_metadata.created_at}, "
                f"files={len(split_metadata.dataset_files)}"
            )

        # B) train_indices, test_indices 作成
        train_indices = []
        test_indices = []
        for i in range(len(dataset)):
            oh, bidx, rc, seq_id = dataset.get_full_record(i)
            seq_str = dataset.id_to_seq[seq_id]
            if seq_str in test_seqs:
                test_indices.append(i)
            else:
                train_indices.append(i)

        sampling = prepare_sampling_resources(
            dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            batch_size=batch_size,
            use_gpu_sampling=use_gpu_sampling,
            device=device,
        )

        ds_train = sampling.train_subset
        ds_test = sampling.test_subset
        train_weights = sampling.train_weights
        test_weights = sampling.test_weights
        train_loader = sampling.train_loader
        test_loader = sampling.test_loader

        if sampling.gpu is not None:
            gpu_sampling = sampling.gpu
            all_onehot = gpu_sampling.all_onehot
            all_bidx = gpu_sampling.all_bidx
            train_idx_tensor = gpu_sampling.train_indices
            test_idx_tensor = gpu_sampling.test_indices
            train_onehot_tensor = gpu_sampling.train_onehot
            train_bidx_tensor = gpu_sampling.train_bidx
            test_onehot_tensor = gpu_sampling.test_onehot
            test_bidx_tensor = gpu_sampling.test_bidx
        else:
            all_onehot = None
            all_bidx = None
            train_idx_tensor = None
            test_idx_tensor = None
            train_onehot_tensor = None
            train_bidx_tensor = None
            test_onehot_tensor = None
            test_bidx_tensor = None

        # -----------------------------
        # 3) ラウンド別 read_counts の総和（Train/Test）
        # -----------------------------
        round_weight_train = [0.0] * num_betas
        round_weight_test = [0.0] * num_betas
        for idx in train_indices:
            _, b_, rc, _ = dataset.get_full_record(idx)
            round_weight_train[b_] += rc
        for idx in test_indices:
            _, b_, rc, _ = dataset.get_full_record(idx)
            round_weight_test[b_] += rc

        # データ全体のラウンドごとのリードカウント分布 (Tensor版)
        data_counts_map_all = build_data_counts_map_gpu(
            dataset=dataset,
            round_list=round_list,
            indices=list(range(len(dataset))),
            device=device,
        )  # Tensor (num_betas, num_seqs)

        # train/test の分布マップをゼロ初期化して作成
        M_all = dataset.num_seqs
        train_data_counts_map = torch.zeros(
            (num_betas, M_all), device=device, dtype=torch.float32
        )
        test_data_counts_map = torch.zeros(
            (num_betas, M_all), device=device, dtype=torch.float32
        )
        for i in train_indices:
            _, bidx, rc, seq_id = dataset.get_full_record(i)
            train_data_counts_map[bidx, seq_id] += rc
        for i in test_indices:
            _, bidx, rc, seq_id = dataset.get_full_record(i)
            test_data_counts_map[bidx, seq_id] += rc

        # -----------------------------
        # 4) 事前学習用 SingleBetaRBM サブセット作成
        # -----------------------------
        # 最終ラウンドと最初のラウンドを取得
        r_final = max(round_list)
        idx_final = dataset.round_to_idx[r_final]
        r_first = min(round_list)
        idx_first = dataset.round_to_idx[r_first]

        if pretrain_E:

            # --- (A) train最終ラウンド上位 N_top_pretrain を取得 (E用)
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
            )

            # --- (B) test最終ラウンド上位 N_top_pretrain を取得 (E用)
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
            )

        # --- (C) train最初のラウンド上位 N_top_pretrain を取得 (G用)
        if pretrain_G:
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
                    dataset.get_full_record(i)[1] == idx_first  # ラウンドが第一ラウンド
                    and dataset.get_full_record(i)[3]
                    in first_top_train_ids  # seq_id がトップに含まれる
                )
            ]

            loader_first_top_train_G = create_weighted_subset_loader(
                dataset,
                first_top_indices_train,
                batch_size=batch_size,
            )

            # --- (D) test最初のラウンド上位 N_top_pretrain を取得 (G用)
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
            )

        # -----------------------------
        # 4-B. SingleBetaRBM 事前学習評価関数
        # -----------------------------
        def pretrain_evaluation_singleRBM(
            rbm: SingleBetaRBM,
            epoch: int,
            train_loader_full: DataLoader,
            test_loader_full: DataLoader,
            train_data_counts_map: torch.Tensor,
            test_data_counts_map: torch.Tensor,
            round_list: List[int],
            data_counts_map_all: torch.Tensor,
            dataset: RnaSeqBetaDataset,
            out_dir: str,
            device: torch.device,
            top_n: int = 100,
            num_samples: int = 1000,
            flag_E_or_G: str = "E",
            train_seqs: Set[str] = set(),
            test_seqs: Set[str] = set(),
        ):
            """
            SingleBetaRBM の事前学習評価用:
              1) Free-Energy ヒスト (train/test/random)
              2) hist_top_N (最終ラウンド(E) or 最初のラウンド(G))
              3) マージナル分布比較 (同上)
            """
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Free-Energyヒスト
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

            # 1) 何を比較するかのラウンド番号リスト
            rounds = [r_final if flag_E_or_G == "E" else r_first]

            # 2) data/train/test のカウントマップを Python の dict に変換
            def tensor_to_dict(t: torch.Tensor) -> Dict[str, float]:
                return {
                    seq: float(t[idx].item())
                    for idx, seq in enumerate(dataset.id_to_seq)
                    if t[idx].item() > 0
                }

            data_dicts = [
                tensor_to_dict(data_counts_map_all[dataset.round_to_idx[rounds[0]]])
            ]
            train_dicts = [
                tensor_to_dict(train_data_counts_map[dataset.round_to_idx[rounds[0]]])
            ]
            test_dicts = [
                tensor_to_dict(test_data_counts_map[dataset.round_to_idx[rounds[0]]])
            ]

            # 3) 出力ファイルパスを定義
            suffix = "E" if flag_E_or_G == "E" else "G"
            out_txt = Path(out_dir) / f"single_distribution_comparison_{suffix}_epoch_{epoch}.txt"

            # 4) 呼び出し
            metrics = print_distribution_comparison_singleBeta(
                rbm=rbm,
                round_list=rounds,
                data_counts_map=data_dicts,
                train_data_counts_map=train_dicts,
                test_data_counts_map=test_dicts,
                output_file=str(out_txt),
                samples_per_round=num_samples,
                device=device_str,
                top_n=top_n,
                epoch=epoch,
                id_to_seq=dataset.id_to_seq,
            )
            return metrics

        # ---------------------------------------------------------------
        # 5) メイン出力ディレクトリを先に定義し、Pretrain結果をその下に保存
        # ---------------------------------------------------------------
        param_str = (
            f"lrMain{lr_main}_lrBeta{lr_beta}"
            f"_reg{reg_lambda}_betaReg{beta_reg_lambda}"
            # f"_reg{reg_lambda}_l1_{l1_lambda}_betaReg{beta_reg_lambda}"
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
        artifact_mgr = ArtifactManager.from_path(output_dir)
        persist_run_metadata(artifact_mgr.base_dir, cfg, device_str)
        checkpoint_mgr = CheckpointManager(artifact_mgr.base_dir)
        experiment_logger = ExperimentLogger(artifact_mgr.base_dir)

        # -----------------------------
        # 5) SingleBetaRBM 事前学習
        # -----------------------------
        if pretrain_G:
            single_rbm_G = SingleBetaRBM(
                D,
                Q,
                int(D * hidden_units_factor_G),
                reg_lambda=reg_lambda,
                l1_lambda=l1_lambda,
            ).to(device)
            optimizer_pre_G = optim.AdamW(single_rbm_G.parameters(), lr=lr_preG)

        def compute_single_rbm_metrics(
            rbm: SingleBetaRBM,
            loader_subset: DataLoader,
            device: torch.device,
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

                    pl_val = (
                        compute_pseudo_likelihood_incr_single(rbm, v_batch, True)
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

        # ----- (G用) 事前学習ループ -----
        # --- 全データを一度 GPU に転送（SingleBetaRBM Pretrain/Eval 共通利用） ---
        onehot_all, bidx_all, seqid_all = dataset.to_gpu_tensors(device)

        if pretrain_G:
            # Pretrain-G 用のサブセットインデックスを GPU tensor 化
            train_idx_tensor_G = torch.tensor(
                first_top_indices_train, dtype=torch.long, device=device
            )

            train_weights_G = torch.tensor(
                [dataset.get_full_record(i)[2] for i in first_top_indices_train],
                dtype=torch.float32,
                device=device,
            )  # ← read_counts をそのまま GPU へ

            test_idx_tensor_G = torch.tensor(
                first_top_indices_test, dtype=torch.long, device=device
            )
            print("\n=== [Pre-training SingleBetaRBM for G (First Round)] ===")
            pretrainG_dir = artifact_mgr.subdir("pretrainG")

            ep_list_preG = []
            tr_loss_list_preG = []
            te_loss_list_preG = []
            tr_recon_list_preG = []
            te_recon_list_preG = []
            tr_pl_list_preG = []
            te_pl_list_preG = []
            dist_metrics_history_G: Dict[int, List[Dict[str, float]]] = {}

            N_train_G = train_idx_tensor_G.size(0)
            sample_probs_G = train_weights_G / train_weights_G.sum()

            for ep in range(epochs_pre_G):
                single_rbm_G.train()
                sum_loss = 0.0
                # ミニバッチに分割して GPU 上で一括処理
                step_cnt = (N_train_G + batch_size - 1) // batch_size
                for _ in range(step_cnt):
                    # --- read_counts ∝ 確率でサンプル ---
                    idx_in_subset = torch.multinomial(
                        sample_probs_G, batch_size, replacement=True
                    )
                    batch_idx = train_idx_tensor_G[idx_in_subset]

                    v_batch = onehot_all[batch_idx]  # GPU 上のワンホット

                    optimizer_pre_G.zero_grad()
                    loss_ = single_beta_cd_loss(single_rbm_G, v_batch, cd_k=cd_k_pre)
                    loss_.backward()
                    optimizer_pre_G.step()

                    B_cur = v_batch.size(0)  # ＝ batch_idx.numel()
                    sum_loss += loss_.item() * B_cur

                # 総サンプル数をカウント
                cnt_data = N_train_G

                avg_loss_train = sum_loss / cnt_data if cnt_data > 0 else 0.0

                # --- 軽量出力 ---
                if (ep % light_interval_preG == 0) or (ep == epochs_pre_G - 1):
                    # GPU テンソル＋インデックスで高速評価
                    # GPUモード用評価（既存の compute_single_rbm_metrics を使用）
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

                # --- 重量出力 ---
                if (ep % heavy_interval_preG == 0) or (ep == epochs_pre_G - 1):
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

                    # G の distribution metrics 履歴をプロット
                    plot_distribution_metrics_history(
                        distribution_metrics_history=dist_metrics_history_G,
                        round_list=[r_first],  # G は最初のラウンドだけ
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
                    print(
                        f"[Pretrain-G Ep={ep}/{epochs_pre_G}] lossTrain={avg_loss_train:.4f}"
                    )
                    experiment_logger.log(
                        phase="pretrain_g",
                        epoch=ep,
                        split="train",
                        metrics={"loss_epoch": avg_loss_train},
                    )

            # G用モデル保存
            pretrainG_path = artifact_mgr.path("pretrainG", "pretrained_single_rbm_G.pth")
            torch.save({"model_state_dict": single_rbm_G.state_dict()}, str(pretrainG_path))
            print(f"[INFO] saved single_rbm_G => {pretrainG_path}")

        if pretrain_E:
            print("\n=== [Pre-training E in BetaPottsRBM with frozen G (Final Round)] ===")

            pretrainE_dir = artifact_mgr.subdir("pretrainE")

            # ------------------------------------------------------------------
            # GPU サンプリング準備（alias 法：累積重みテーブルを事前計算 & キャッシュ）
            # ------------------------------------------------------------------
            train_indices_E = [
                i for i in train_indices if dataset.get_full_record(i)[1] == idx_final
            ]
            train_idx_tensor_E = torch.tensor(
                train_indices_E, dtype=torch.long, device=device
            )
            train_weights_E = torch.tensor(
                [dataset.get_full_record(i)[2] for i in train_indices_E],
                dtype=torch.float32,
                device=device,
            )
            cumw_E = train_weights_E.cumsum(dim=0)  # (N_E,)
            total_w_E = cumw_E[-1]  # スカラー

            # (1) BetaPottsRBM を準備し、Gパラメータをロードして凍結
            pretrain_model_E = BetaPottsRBM(
                D=D,
                Q=Q,
                hidden_units=int(D * hidden_units_factor_E),
                num_betas=num_betas,
                hidden_units_g=int(D * hidden_units_factor_G),
                reg_lambda=reg_lambda,
                beta_reg_lambda=0.0,
                l1_lambda=l1_lambda,
                diversity_lambda=diversity_lambda,
                use_non_negative=use_non_negative,
            ).to(device)
            if pretrain_G:
                # 学習済み G をコピー
                checkpoint_G = torch.load(pretrainG_path, map_location=device)
                single_rbm_G.load_state_dict(checkpoint_G["model_state_dict"])
                with torch.no_grad():
                    pretrain_model_E.U.copy_(single_rbm_G.W)
                    pretrain_model_E.c_v.copy_(single_rbm_G.b_v)
                    pretrain_model_E.b_ht.copy_(single_rbm_G.b_h)

            else:
                with torch.no_grad():
                    # Gがない場合はゼロ初期化
                    pretrain_model_E.U.copy_(torch.zeros_like(pretrain_model_E.U))
                    pretrain_model_E.c_v.copy_(torch.zeros_like(pretrain_model_E.c_v))
                    pretrain_model_E.b_ht.copy_(torch.zeros_like(pretrain_model_E.b_ht))
            # ---------------- β を固定したい場合ここを追加 ----------------
            if pretrain_model_E.beta_schedule.K > 2:
                pretrain_model_E.beta_schedule.diff_params.requires_grad_(False)
            # --------------------------------------------------------------

            # G パラメータは常に凍結
            for p in (pretrain_model_E.U, pretrain_model_E.c_v, pretrain_model_E.b_ht):
                p.requires_grad = False

            # オプティマイザ：E の W / b_v / b_h だけ
            optimizer_pre_E = optim.AdamW(
                [pretrain_model_E.W, pretrain_model_E.b_v, pretrain_model_E.b_h],
                lr=lr_preE,
            )

            # (2) 最終ラウンド固定でEのみCD学習
            ep_list_preE = []
            tr_loss_list_preE = []
            te_loss_list_preE = []
            tr_recon_list_preE = []
            te_recon_list_preE = []
            tr_pl_list_preE = []
            te_pl_list_preE = []
            dist_metrics_history_E = {}

            for ep in range(epochs_pre_E):
                pretrain_model_E.train()
                sum_loss = 0.0
                cnt = 0

                # --- alias 法（cumw_E, searchsorted）でバッチを構築 ---
                N_train_E = train_idx_tensor_E.size(0)
                steps_per_ep = (N_train_E + batch_size - 1) // batch_size
                for _ in range(steps_per_ep):
                    rand_vals = torch.rand(batch_size, device=device) * total_w_E
                    sel = torch.searchsorted(cumw_E, rand_vals)
                    batch_idx = train_idx_tensor_E[sel]  # (batch_size,)

                    v_batch = onehot_all[batch_idx]  # GPU Tensor (B, D*Q)
                    bidx = torch.full(
                        (v_batch.size(0),), idx_final, device=device, dtype=torch.long
                    )

                    optimizer_pre_E.zero_grad()
                    vneg, _ = pretrain_model_E(v_batch, bidx)
                    loss_val, _, _ = compute_loss(
                        pretrain_model_E, v_batch, bidx, vneg, bidx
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
                # light_interval_preE: CD Loss, 再構成誤差, -LogPL の履歴とグラフ出力
                if (ep % light_interval_preE == 0) or (ep == epochs_pre_E - 1):
                    # トレーニング/Test メトリクス計算
                    tr_loss, tr_recon, tr_pl = compute_beta_metrics(
                        pretrain_model_E,
                        loader_final_top_train_E,
                        device,
                        idx_final,
                        cd_k_pre,
                    )
                    te_loss, te_recon, te_pl = compute_beta_metrics(
                        pretrain_model_E,
                        loader_final_top_test_E,
                        device,
                        idx_final,
                        cd_k_pre,
                    )
                    ep_list_preE.append(ep)
                    tr_loss_list_preE.append(tr_loss)
                    te_loss_list_preE.append(te_loss)
                    tr_recon_list_preE.append(tr_recon)
                    te_recon_list_preE.append(te_recon)
                    tr_pl_list_preE.append(tr_pl)
                    te_pl_list_preE.append(te_pl)
                    # 学習曲線プロット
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
                # heavy_interval_preE: 分布比較, 自由エネルギーヒストグラム, メトリクス履歴
                if (ep % heavy_interval_preE == 0) or (ep == epochs_pre_E - 1):
                    # 分布比較 (最終ラウンドのみ)
                    dist_metrics = print_distribution_comparison(
                        rbm=pretrain_model_E,
                        data_counts_map=data_counts_map_all,
                        round_list=[r_final],
                        output_file=str(
                            artifact_mgr.path(
                                "pretrainE", f"dist_comp_E_epoch_{ep}.txt"
                            )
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
                    # Free-Energy ヒストグラム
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
                    fe_rand_dict = {idx_final: fe_rand}
                    plot_free_energy_histogram_by_beta(
                        energies_train_by_beta=fe_train,
                        energies_test_by_beta=fe_test,
                        energies_rand_by_beta={idx_final: fe_rand},
                        epoch=ep,
                        out_dir=str(pretrainE_dir),
                        bins=50,
                    )
                    # メトリクス履歴プロット
                    plot_distribution_metrics_history(
                        distribution_metrics_history=dist_metrics_history_E,
                        round_list=[r_final],
                        out_path=str(
                            artifact_mgr.path(
                                "pretrainE", f"dist_metrics_history_E_epoch_{ep}.png"
                            )
                        ),
                    )
                    for metric_entry in dist_metrics or []:
                        experiment_logger.log(
                            phase="pretrain_e_distribution",
                            epoch=ep,
                            split=f"round_{r_final}",
                            metrics=metric_entry,
                        )

            with torch.no_grad():
                # 現在の β スケジュール（最後の値が βmax）
                betas = pretrain_model_E.beta_schedule().detach()
                beta_max = betas[-1].item()

                # E 系パラメータを βmax 倍して上書き
                pretrain_model_E.W *= beta_max
                pretrain_model_E.b_v *= beta_max
                pretrain_model_E.b_h *= beta_max

                # 2 つ目以降の β を 1.0 に固定
                if pretrain_model_E.beta_schedule.K > 2:
                    # softplus(diff)=0 になるように diff≈-20 に
                    pretrain_model_E.beta_schedule.diff_params.data.fill_(-50.0)
            # (3) モデル保存
            pretrainE_path = artifact_mgr.path("pretrainE", "pretrained_E_in_BetaPottsRBM.pth")
            torch.save({"model_state_dict": pretrain_model_E.state_dict()}, str(pretrainE_path))
            print(f"[INFO] saved E-in-BetaPottsRBM => {pretrainE_path}")
        # -----------------------------
        # 6) BetaPottsRBM 構築 + 事前学習重みの読み込み (EとG)
        # -----------------------------
        if epochs_main <= 0:
            print("[INFO] No main training epochs specified, exiting.")
            experiment_logger.close()
            return

        rbm = BetaPottsRBM(
            D=D,
            Q=Q,
            hidden_units=int(D * hidden_units_factor_E),  # E 用ユニット数
            num_betas=num_betas,
            hidden_units_g=int(D * hidden_units_factor_G),  # G 用ユニット数
            reg_lambda=reg_lambda,
            beta_reg_lambda=beta_reg_lambda,
            l1_lambda=l1_lambda,
            diversity_lambda=diversity_lambda,
            use_non_negative=use_non_negative,
        ).to(device)

        # (E用) 事前学習済みからコピー
        if pretrain_E:
            checkpoint_E = torch.load(pretrainE_path, map_location=device)
            # pretrain_model_E は「Pre-training E」で定義した BetaPottsRBM
            pretrain_model_E.load_state_dict(checkpoint_E["model_state_dict"])
            with torch.no_grad():
                # 最後の β 値でスケーリングされていた E 部分を main モデルに移植
                beta_max = rbm.beta_schedule().to(device)[-1].item()
                rbm.W.copy_(pretrain_model_E.W / beta_max)
                rbm.b_v.copy_(pretrain_model_E.b_v / beta_max)
                rbm.b_h.copy_(pretrain_model_E.b_h / beta_max)
            print("[INFO] Copied E parameters from pretrained BetaPottsRBM to main model")

        # (G用) 事前学習済みからコピー
        if pretrain_G:
            checkpoint_G = torch.load(pretrainG_path, map_location=device)
            single_rbm_G.load_state_dict(checkpoint_G["model_state_dict"])
            with torch.no_grad():
                rbm.U.copy_(single_rbm_G.W)  # G は β scaling 非適用
                rbm.c_v.copy_(single_rbm_G.b_v)
                rbm.b_ht.copy_(single_rbm_G.b_h)
            print("[INFO] Copied G parameters from single_rbm_G to BetaPottsRBM")

        # オプティマイザとスケジューラ準備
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
            max_lr_list = [lr_main, lr_main, lr_beta]
        else:
            max_lr_list = lr_main

        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr_list,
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

        # 活性化スパース性のための目標確率を計算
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

        # PCDチェーン初期化 (各βごとにbatch_size分)
        persistent_buffers = None
        if use_pcd:
            chain_count = batch_size
            persistent_buffers = []
            for _ in range(num_betas):
                cats_2d = torch.randint(Q, (chain_count, D), device=device)
                one_hot_init = F.one_hot(cats_2d, num_classes=Q).float()
                persistent_buffers.append(one_hot_init.view(chain_count, D * Q))

        print("\n=== [Main Training BetaPottsRBM] ===")
        # --------------------------------------
        # 本学習ループ
        # --------------------------------------
        for ep in range(start_epoch, epochs_main):
            print(f"\n== [Epoch {ep}/{epochs_main}] ==")
            start_time = time.time()
            rbm.train()
            sum_loss_ep = 0.0
            count_train_ep = 0
            step_count = 0
            step_sum_time = 0.0

            if not use_gpu_sampling:
                # CPU DataLoaderを使うモード
                for v_batch_cpu, bidx_batch_cpu in train_loader:
                    step_start = time.time()
                    B_ = v_batch_cpu.size(0)
                    count_train_ep += B_
                    v_batch = v_batch_cpu.to(device)
                    bidx_batch = bidx_batch_cpu.to(device)

                    optimizer.zero_grad()
                    if use_pcd:
                        total_batch_loss = torch.tensor(0.0, device=device)
                        unique_betas = bidx_batch.unique()
                        for b_ in unique_betas:
                            mask_ = bidx_batch == b_
                            v_sub = v_batch[mask_]
                            size_sub = v_sub.size(0)
                            if size_sub == 0:
                                continue
                            # バッファサイズチェック
                            buf = persistent_buffers[b_]
                            chain_count = buf.size(0)
                            if size_sub > chain_count:
                                # サブバッチサイズがチェーン長を超える場合はchain_countにカット
                                perm = torch.randperm(size_sub, device=device)[:chain_count]
                                v_sub = v_sub[perm]
                                size_sub = chain_count
                            buf_sub = buf[:size_sub]
                            for _ in range(cd_steps_main):
                                buf_sub, _ = rbm(
                                    buf_sub,
                                    torch.full(
                                        (size_sub,), b_, device=device, dtype=torch.long
                                    ),
                                )
                            persistent_buffers[b_][:size_sub] = buf_sub
                            neg_samples = buf_sub
                            neg_bidx = torch.full(
                                (size_sub,), b_, device=device, dtype=torch.long
                            )
                            loss_val_sub, _, _ = compute_loss(
                                rbm,
                                v_sub,
                                torch.full(
                                    (size_sub,), b_, device=device, dtype=torch.long
                                ),
                                neg_samples,
                                neg_bidx,
                            )
                            total_batch_loss += loss_val_sub * float(size_sub)

                        # --- 活性化スパース性損失の計算（最終ラウンドのみ） ---
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            # 順伝播の活性化確率を取得
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)

                            final_round_mask = bidx_batch == idx_final
                            if final_round_mask.any():
                                p_h_final_round = p_h_E_positive[final_round_mask]
                                sparsity_loss = compute_activation_sparsity_loss(
                                    p_h_final_round, target_sparsity_p
                                )
                                total_batch_loss += (
                                    activation_sparsity_lambda * sparsity_loss
                                )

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
                        loss_val, _, _ = compute_loss(
                            rbm, v_batch, bidx_batch, vneg, bidx_batch
                        )

                        # --- 活性化スパース性損失の計算（最終ラウンドのみ） ---
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)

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
                # GPUサンプリングモード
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
                                    torch.full(
                                        (size_sub,), b_, device=device, dtype=torch.long
                                    ),
                                )
                            persistent_buffers[b_][:size_sub] = buf_sub
                            neg_samples = buf_sub
                            neg_bidx = torch.full(
                                (size_sub,), b_, device=device, dtype=torch.long
                            )
                            loss_val_sub, _, _ = compute_loss(
                                rbm,
                                v_sub,
                                torch.full(
                                    (size_sub,), b_, device=device, dtype=torch.long
                                ),
                                neg_samples,
                                neg_bidx,
                            )
                            total_batch_loss += loss_val_sub * float(size_sub)

                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)

                            final_round_mask = bidx_batch == idx_final
                            if final_round_mask.any():
                                p_h_final_round = p_h_E_positive[final_round_mask]
                                sparsity_loss = compute_activation_sparsity_loss(
                                    p_h_final_round, target_sparsity_p
                                )
                                total_batch_loss += (
                                    activation_sparsity_lambda * sparsity_loss
                                )

                        total_batch_loss = total_batch_loss / float(batch_size)
                        total_batch_loss.backward()

                        debug_dir = artifact_mgr.subdir("debug_initial")
                        if ep == start_epoch and step_idx == 0:
                            print("[DEBUG]  optimizer.step() 前の分布を計算中 …")

                            # 6) Free-Energy 分布ヒストグラム by β
                            if not use_gpu_sampling:
                                train_loader_for_fe = train_loader
                                test_loader_for_fe = test_loader
                            else:
                                train_loader_for_fe = DataLoader(
                                    ds_train, batch_size=batch_size
                                )
                                test_loader_for_fe = DataLoader(
                                    ds_test, batch_size=batch_size
                                )

                            train_energies_by_beta = (
                                compute_free_energy_for_loader_by_beta_subset(
                                    rbm,
                                    train_loader_for_fe,
                                    device,
                                    max_samples_per_beta=samples_for_distribution_main,
                                )
                            )
                            test_energies_by_beta = (
                                compute_free_energy_for_loader_by_beta_subset(
                                    rbm,
                                    test_loader_for_fe,
                                    device,
                                    max_samples_per_beta=samples_for_distribution_main,
                                )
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
                        loss_val, _, _ = compute_loss(
                            rbm, v_batch, bidx_batch, vneg, bidx_batch
                        )
                        # --- 活性化スパース性損失の計算（最終ラウンドのみ） ---
                        if activation_sparsity_lambda > 0 and target_sparsity_p > 0:
                            (_, (p_h_E_positive, _)) = rbm.sample_h(v_batch, bidx_batch)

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

            # --- 軽量出力: チェックポイント保存・軽ログ・学習曲線更新など ---
            if (ep % light_interval_main == 0) or (ep == epochs_main - 1):
                print(f"[INFO] Start light eval at Epoch {ep}")

                rbm.eval()

                # チェックポイント保存
                sum_test_loss_ = 0.0
                sum_test_count_ = 0

                if not use_gpu_sampling:
                    for v_batch_cpu, bidx_batch_cpu in test_loader:
                        Bv_ = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        sum_test_count_ += Bv_
                        vneg = v_batch.clone()
                        for _ in range(cd_steps_main):
                            vneg, _ = rbm(vneg, bidx_batch)
                        l_val, _, _ = compute_loss(
                            rbm, v_batch, bidx_batch, vneg, bidx_batch
                        )
                        sum_test_loss_ += l_val.item() * Bv_
                else:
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
                        l_val, _, _ = compute_loss(
                            rbm, v_batch, bidx_batch, vneg, bidx_batch
                        )
                        sum_test_loss_ += l_val.item() * Bv_
                        step_idx_test += 1

                # 2) 再構成誤差の計算（train / test）
                if not use_gpu_sampling:
                    sum_recon_train = 0.0
                    cnt_recon_train = 0
                    for v_batch_cpu, bidx_batch_cpu in train_loader:
                        Btr = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                        sum_recon_train += err_ * Btr
                        cnt_recon_train += Btr
                    avg_recon_train = sum_recon_train / max(cnt_recon_train, 1e-12)
                else:
                    recon_dict_train, _ = compute_round_wise_recon_and_pl(
                        rbm,
                        train_onehot_tensor,
                        train_bidx_tensor,
                        device,
                        num_betas,
                        cd_steps=cd_steps_main,
                        single_random_site=True,
                        batch_size=batch_size,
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
                    for v_batch_cpu, bidx_batch_cpu in test_loader:
                        Bv_ = v_batch_cpu.size(0)
                        v_batch = v_batch_cpu.to(device)
                        bidx_batch = bidx_batch_cpu.to(device)
                        err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                        sum_recon_test += err_ * Bv_
                        cnt_recon_test += Bv_
                    avg_recon_test = sum_recon_test / max(cnt_recon_test, 1e-12)
                else:
                    recon_dict_test, _ = compute_round_wise_recon_and_pl(
                        rbm,
                        test_onehot_tensor,
                        test_bidx_tensor,
                        device,
                        num_betas,
                        cd_steps=cd_steps_main,
                        single_random_site=True,
                        batch_size=batch_size,
                    )
                    numerator = 0.0
                    denom = 0.0
                    for r_i in range(num_betas):
                        val = recon_dict_test.get(r_i, None)
                        if val is not None and round_weight_test[r_i] > 0:
                            numerator += round_weight_test[r_i] * val
                            denom += round_weight_test[r_i]
                    avg_recon_test = numerator / max(denom, 1e-12)

                # 3) ラウンドごとの再構成誤差 & 疑似尤度を計算
                recon_dict_tr, pl_dict_tr = compute_round_wise_recon_and_pl(
                    rbm,
                    (
                        train_onehot_tensor
                        if use_gpu_sampling
                        else dataset.onehot_cpu.to(device)
                    ),
                    train_bidx_tensor if use_gpu_sampling else dataset.bidx_cpu.to(device),
                    device,
                    num_betas,
                    cd_steps=cd_steps_main,
                    single_random_site=True,
                    batch_size=batch_size,
                )
                recon_dict_te, pl_dict_te = compute_round_wise_recon_and_pl(
                    rbm,
                    (
                        test_onehot_tensor
                        if use_gpu_sampling
                        else dataset.onehot_cpu.to(device)
                    ),
                    test_bidx_tensor if use_gpu_sampling else dataset.bidx_cpu.to(device),
                    device,
                    num_betas,
                    cd_steps=cd_steps_main,
                    single_random_site=True,
                    batch_size=batch_size,
                )
                # 全体 -Log PL の計算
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
                ckpt_path = checkpoint_mgr.save(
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

                # 10) パラメータ統計プロット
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

                # 11) ラウンドごとの履歴プロット
                round_metrics_fig = artifact_mgr.path(
                    f"round_wise_metrics_history_epoch_{ep}.png"
                )
                plot_round_wise_metrics_history(
                    round_list,
                    round_recon_history_train,
                    round_recon_history_test,
                    round_pl_history_train,
                    round_pl_history_test,
                    str(round_metrics_fig),
                )

                # training history / params stats / beta schedule history はここで継続
            else:
                avg_train_loss = sum_loss_ep / max(count_train_ep, 1e-12)
                print(
                    f"(epoch={ep}) train_loss={avg_train_loss:.4f} [no test evaluation now]"
                )
                experiment_logger.log(
                    phase="main",
                    epoch=ep,
                    split="train",
                    metrics={"loss": avg_train_loss},
                )

            # --- 重量出力: distribution 比較・Free-Energy ヒストグラム・TopN・マージナルなど ---
            if (ep % heavy_interval_main == 0) or (ep == epochs_main - 1):
                print(f"[INFO] Start heavy eval at Epoch {ep}")

                # 5) 分布比較・メトリクス保存
                dist_comp_file = artifact_mgr.path(
                    f"distribution_comparison_epoch_{ep}.txt"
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

                # 6) Free-Energy 分布ヒストグラム by β
                if not use_gpu_sampling:
                    train_loader_for_fe = train_loader
                    test_loader_for_fe = test_loader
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
                            rbm, samples_for_distribution_main, D, Q, bidx_, device
                        )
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
                dist_metrics_fig = artifact_mgr.path(
                    f"distribution_metrics_history_epoch_{ep}.png"
                )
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

            # 評価フェーズ

        # 最終的なβ値を表示
        final_betas = rbm.beta_schedule().detach().cpu().numpy()
        print("\n=== Learned Beta values ===")
        for i, r_ in enumerate(round_list):
            print(f"  round={r_} -> beta_idx={i}, Beta={final_betas[i]:.4f}")

        experiment_logger.close()
        print("[Done]")


    # =====================================================================================
    # 8. メイン実行
    # =====================================================================================


def run_training(config: Optional[TrainingConfig] = None) -> None:
    """Helper compatible with existing call sites to run training."""
    trainer = Trainer(config)
    trainer.run()


__all__ = ["Trainer", "run_training"]
