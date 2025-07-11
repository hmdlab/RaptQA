#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SELEX RBM Core Module
---------------------

依存ライブラリ：
    torch, numpy, pandas, matplotlib

使用方法の概要：
    python selex_rbm_core.py

"""
import glob
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Literal, Optional, Set, Tuple

import matplotlib

matplotlib.use("Agg")  # 画像ファイル保存のため
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


# =====================================================================================
# 0. グローバル設定：torch の再現性とデバイス設定
# =====================================================================================
def init_seed(seed: int = 1234):
    """
    再現性のためのシード固定。
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


init_seed(12345678)


def pick_free_gpu() -> str:
    """
    利用可能なGPUのうち最も空きメモリが大きいものを選択。
    見つからなければCPUを返す。
    """
    if not torch.cuda.is_available():
        return "cpu"
    try:
        device_count = torch.cuda.device_count()
        best_device = None
        best_free_mem = 0
        for i in range(device_count):
            free_mem, _ = torch.cuda.mem_get_info(i)
            if free_mem > best_free_mem:
                best_free_mem = free_mem
                best_device = i
        if best_device is None:
            return "cuda:0"
        return f"cuda:{best_device}"
    except RuntimeError:
        return "cuda:0"


# =====================================================================================
# 1. Dataset: RnaSeqBetaDataset （シーケンスを整数IDで管理）
# =====================================================================================
class RnaSeqBetaDataset(Dataset):
    """
    - SELEXの複数ラウンドCSVから (one-hotベクトル, round_idx, read_count, seq_id) を取り出すDataset。
    - シーケンス文字列を整数IDで管理し、one-hot変換は必要時に行う（GPUへの不要な全載せを回避）。
    - すべてのシーケンス長が最頻長（mode_length）に揃っている前提で、それ以外を破棄。
    """

    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir

        # 1) CSVファイルを探索・読み込み
        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files in '{data_dir}'")

        round_data_map: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
        length_counter: Counter = Counter()

        for csv_path in csv_files:
            fname = os.path.basename(csv_path)
            round_num = self._extract_round(fname)
            if round_num is None:
                continue
            # df = pd.read_csv(csv_path)
            # read only needed columns with correct dtypes
            df = pd.read_csv(
                csv_path,
                usecols=["Aptamer_sequence", "read_counts"],
                dtype={"Aptamer_sequence": str, "read_counts": float},
            )

            if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
                raise ValueError(f"CSV {fname} missing required columns.")
            # for _, row in df.iterrows():
            #     seq_ = str(row["Aptamer_sequence"]).upper().strip()
            #     seq_ = seq_.replace("T", "U")  # DNAならUに置換
            #     rc_ = float(row["read_counts"])
            #     length_counter[len(seq_)] += rc_
            #     round_data_map[round_num].append((seq_, rc_))
            # vectorized cleanup of sequences
            seqs = (
                df["Aptamer_sequence"]
                .str.upper()
                .str.strip()
                .str.replace("T", "U", regex=False)
            )
            rcs = df["read_counts"].values
            for seq_, rc_ in zip(seqs, rcs):
                length_counter[len(seq_)] += rc_
                round_data_map[round_num].append((seq_, float(rc_)))

        if not round_data_map:
            raise ValueError("No valid SELEX data found in CSV files.")

        # 2) 最頻長 (mode_length) を求める
        self.mode_length = length_counter.most_common(1)[0][0]
        print(f"[INFO] mode_length = {self.mode_length}")

        # 3) ラウンド順ソート・マッピング
        self.rounds_sorted = sorted(round_data_map.keys())
        self.round_to_idx = {r: i for i, r in enumerate(self.rounds_sorted)}
        self.num_betas = len(self.rounds_sorted)
        print(f"[INFO] Rounds => {self.rounds_sorted} (num_betas={self.num_betas})")

        # 4) モード長にフィルタした (round_idx, seq_str, read_count) を集約
        data_list_raw: List[Tuple[int, str, float]] = []
        for rnum in self.rounds_sorted:
            bidx = self.round_to_idx[rnum]
            for seq_str, rc in round_data_map[rnum]:
                if len(seq_str) == self.mode_length:
                    data_list_raw.append((bidx, seq_str, rc))

        if not data_list_raw:
            raise ValueError("No sequences of mode_length found after filtering.")

        # 5) 全ユニークシーケンスに整数IDを割り当て
        self.seq_to_id: Dict[str, int] = {}
        self.id_to_seq: List[str] = []
        next_seq_id = 0
        for _, seq_str, _ in data_list_raw:
            if seq_str not in self.seq_to_id:
                self.seq_to_id[seq_str] = next_seq_id
                self.id_to_seq.append(seq_str)
                next_seq_id += 1

        self.num_seqs = next_seq_id
        print(f"[INFO] Unique sequences (mode_length) = {self.num_seqs}")

        # 6) data_list: (seq_id, round_idx, read_count) のタプルを作成
        self.data_list: List[Tuple[int, int, float]] = []
        for bidx, seq_str, rc in data_list_raw:
            seq_id = self.seq_to_id[seq_str]
            self.data_list.append((seq_id, bidx, rc))

        self._length = len(self.data_list)
        print(f"[INFO] Final usable data size = {self._length}")

        # 7) one-hotテンソルは「CPU上のみ」で保持。必要時にGPU転送。
        #    (形状: (N_all, D*4))
        self.D = self.mode_length
        self.Q = 4
        onehot_list = []
        bidx_list = []
        seq_id_list = []
        weights_list = []
        for seq_id, bidx, rc in self.data_list:
            seq_str = self.id_to_seq[seq_id]
            oh = self._seq_to_onehot_tensor(seq_str)  # CPU Tensor (D*4,)
            onehot_list.append(oh)
            bidx_list.append(bidx)
            seq_id_list.append(seq_id)
            weights_list.append(rc)
        self.onehot_cpu = torch.stack(onehot_list, dim=0)  # (N_all, D*4) CPU
        self.bidx_cpu = torch.tensor(bidx_list, dtype=torch.long)  # (N_all,)
        self.seq_id_cpu = torch.tensor(seq_id_list, dtype=torch.long)  # (N_all,)
        self.weights_cpu = torch.tensor(weights_list, dtype=torch.float32)  # (N_all,)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float, int]:
        """
        DataLoader用：必要に応じてGPU転送。
        出力:
            - onehot_tensor: Tensor (D*4,) on CPU
            - round_idx: int
            - read_count: float
            - seq_id: int
        """
        seq_id, bidx, rc = self.data_list[idx]
        oh = self.onehot_cpu[idx]
        return oh, bidx, rc, seq_id

    def get_weights(self) -> List[float]:
        """
        read_counts のリスト (CPU上)。
        """
        return self.weights_cpu.tolist()

    def get_num_betas(self) -> int:
        return self.num_betas

    def get_mode_length(self) -> int:
        return self.mode_length

    def get_rounds_sorted(self) -> List[int]:
        return self.rounds_sorted

    def get_full_record(self, idx: int) -> Tuple[torch.Tensor, int, float, int]:
        """
        (onehot_tensor (CPU), round_idx, read_count, seq_id) を返す
        """
        seq_id, bidx, rc = self.data_list[idx]
        oh = self.onehot_cpu[idx]
        return oh, bidx, rc, seq_id

    def id_to_sequence(self, seq_id: int) -> str:
        return self.id_to_seq[seq_id]

    @staticmethod
    def _extract_round(fname: str) -> Optional[int]:
        """
        ファイル名から"\d+R" を検出し、round数を返す。マッチしない場合はNone。
        """
        m = re.search(r"(\d+)R", fname)
        return int(m.group(1)) if m else None

    @staticmethod
    def _seq_to_onehot_tensor(seq: str) -> torch.Tensor:
        """
        文字列 seq (長さ D) を one-hot Tensor (D*4,) に変換 (CPU)。
        A→0, C→1, G→2, U→3 の順。
        """
        D = len(seq)
        oh = torch.zeros(D * 4, dtype=torch.float32)
        mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
        for i, base in enumerate(seq):
            idx = mapping.get(base)
            if idx is not None:
                oh[i * 4 + idx] = 1.0
        return oh

    def to_gpu_tensors(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        GPUサンプリング用：CPU上の onehot, bidx, seq_id をまとめて GPU に転送し返す。
        """
        onehot_gpu = self.onehot_cpu.to(device)
        bidx_gpu = self.bidx_cpu.to(device)
        seq_id_gpu = self.seq_id_cpu.to(device)
        return onehot_gpu, bidx_gpu, seq_id_gpu


# =====================================================================================
# 2. SeqSubset （Dataset の機能を委譲したまま Subset 運用）
# =====================================================================================
class SeqSubset(Subset):
    """
    Subsetの機能を継承しつつ、ラップして attribute を透過。
    """

    def __getattr__(self, item):
        return getattr(self.dataset, item)


# =====================================================================================
# 3. SingleBetaRBM
# =====================================================================================
class SingleBetaRBM(nn.Module):
    """
    通常のPotts型RBM (β=1固定)。
    visible: (D, Q)、hidden: (H) の標準的な実装。
    """

    def __init__(self, D: int, Q: int, hidden_units: int, reg_lambda: float = 0.0):
        """
        Args:
            D: シーケンス長
            Q: カテゴリ数 (通常4)
            hidden_units: 隠れユニット数 H
            reg_lambda: L2,1正則化ハイパーパラメータ
        """
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.reg_lambda = reg_lambda

        # scale = 0.5
        scale = 0.1
        # 重み: (D, Q, H)
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        # visibleバイアス: (D, Q)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        # hiddenバイアス: (H,)
        self.b_h = nn.Parameter(-torch.ones(hidden_units))

    def sample_h(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        隠れ層をサンプリングする。
        Args:
            v: (B, D*Q) one-hot入力
        Returns:
            h: (B, H) バイナリサンプル
            p_h: (B, H) 活性化確率
        """
        B = v.size(0)
        W2d = self.W.view(self.D * self.Q, self.hidden_units)  # (D*Q, H)
        lin = v @ W2d + self.b_h  # (B, H)
        p_h = torch.sigmoid(lin)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        visible層をカテゴリーごとにサンプリングしてワンホットで返す。
        Args:
            h: (B, H) 隠れ層バイナリ
        Returns:
            v_out: (B, D*Q) ワンホットサンプル
            probs: (B, D*Q) カテゴリごとの確率
        """
        B = h.size(0)
        # Wを (H, D*Q) に変形
        W2dT = self.W.permute(2, 0, 1).reshape(
            self.hidden_units, self.D * self.Q
        )  # (H, D*Q)
        lin = h @ W2dT  # (B, D*Q)
        lin = lin.view(B, self.D, self.Q) + self.b_v.unsqueeze(0)  # (B, D, Q)
        # 各位置ごとにソフトマックス
        probs = F.softmax(lin.view(B * self.D, self.Q), dim=1)  # (B*D, Q)
        cat = torch.multinomial(probs, 1)  # (B*D, 1)
        oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)  # (B*D, Q)
        v_out = oh.view(B, self.D * self.Q)
        return v_out, probs.view(B, self.D * self.Q)

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        1ステップCD用forward: visible -> hidden -> visible_recon
        Args:
            v: (B, D*Q)
        Returns:
            v_recon: (B, D*Q) サンプルされたvisible
            p_v: (B, D*Q) 出力確率
        """
        h, _ = self.sample_h(v)
        v_recon, p_v = self.sample_v(h)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """
        自由エネルギーを計算。
        F(v) = - [ Σ_i Σ_c v_{i,c} b_{v,i,c} + Σ_j softplus( Σ_i Σ_c v_{i,c} W_{i,c,j} + b_{h,j} ) ]
        Args:
            v: (B, D*Q) one-hot
        Returns:
            Tensor (B,) 各サンプルの自由エネルギー
        """
        B = v.size(0)
        v3d = v.view(B, self.D, self.Q)  # (B, D, Q)
        vbias_term = (v3d * self.b_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

        v2d = v  # (B, D*Q)
        W2d = self.W.view(self.D * self.Q, self.hidden_units)  # (D*Q, H)
        lin = v2d @ W2d + self.b_h  # (B, H)
        hidden_term = F.softplus(lin).sum(dim=1)  # (B,)

        return -(vbias_term + hidden_term)

    def l2_1_regularization(self) -> torch.Tensor:
        """
        WのL2,1正則化:
        Σ_j ( Σ_{i,c} |W_{i,c,j}| )^2
        """
        if self.reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        W_abs = self.W.abs()  # (D, Q, H)
        reg = (W_abs.sum(dim=(0, 1)) ** 2).sum()  # 各隠れユニットごとのL1の2乗を合計
        return 0.5 * self.reg_lambda * reg

    def regularization_loss(self) -> torch.Tensor:
        return self.l2_1_regularization()


def single_beta_cd_loss(
    rbm: SingleBetaRBM, v0: torch.Tensor, cd_k: int = 1
) -> torch.Tensor:
    """
    CD-k損失 (β=1):
    CD = <F(v0)> - <F(vk)> + 正則化
    Args:
        rbm: SingleBetaRBM
        v0: (B, D*Q) バッチ
        cd_k: CDステップ数
    Returns:
        Tensor scalar
    """
    F0 = rbm.free_energy(v0).mean()
    vk = v0.clone()
    for _ in range(cd_k):
        vk, _ = rbm(vk)
    Fk = rbm.free_energy(vk).mean()
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    return cd_val + reg_val


def print_distribution_comparison_singleBeta(
    rbm: SingleBetaRBM,
    round_list: List[int],
    data_counts_map: List[Dict[str, float]],
    train_data_counts_map: List[Dict[str, float]],
    test_data_counts_map: List[Dict[str, float]],
    output_file: str,
    samples_per_round: int,
    device: str,
    top_n: int,
    epoch: int,
    id_to_seq: List[str] = None,
):
    """
    Roundごとに、SingleBetaRBM (β=1) からサンプルを生成し、分布比較 + hist_top_100 を出力。
    """
    with open(output_file, "w") as f:
        f.write("=== SingleBetaRBM Distribution Comparison ===\n\n")
        f.write(f" Epoch={epoch}\n\n")

    model_counts_map = [defaultdict(float) for _ in range(len(round_list))]

    # ラウンドごとにサンプリング(同じモデルだが、各 round に対して separate で解析)
    for bidx in range(len(round_list)):
        r_ = round_list[bidx]
        v_samps = sample_from_single_rbm(
            rbm, num_samples=samples_per_round, burn_in=50, device=device
        )
        for i in range(samples_per_round):
            seq_i = onehot_to_rna_seq(v_samps[i])
            model_counts_map[bidx][seq_i] += 1.0

    metrics_by_round = [None] * len(round_list)
    with open(output_file, "a") as f:
        f.write(f"\n[Compare top {top_n} patterns]\n")
        for bidx in range(len(round_list)):
            r_ = round_list[bidx]
            f.write(f"\n--- Round={r_} => bidx={bidx} ---\n")

            # Data vs Model
            data_c = data_counts_map[bidx]
            model_c = model_counts_map[bidx]
            data_vec = torch.tensor(
                [data_c.get(seq, 0.0) for seq in id_to_seq],
                dtype=torch.float32,
            )
            model_vec = torch.tensor(
                [model_c.get(seq, 0.0) for seq in id_to_seq],
                dtype=torch.float32,
            )

            print_top_n_patterns(
                data_vec, model_vec, id_to_seq, top_n=top_n, out_file=output_file
            )
            print_top_n_patterns_by_model(
                model_vec, data_vec, id_to_seq, top_n=top_n, out_file=output_file
            )

            dist_metrics = compute_distribution_metrics(data_vec, model_vec)
            metrics_by_round[bidx] = dist_metrics
            f.write("[Distribution metrics]\n")
            for k, v_ in dist_metrics.items():
                f.write(f"  {k} = {v_:.6f}\n")

            fig_title = f"SingleBetaRBM Round {r_} (Epoch={epoch})"
            hist_png = os.path.join(
                os.path.dirname(output_file),
                f"single_rbm_hist_top_{top_n}_round_{r_}_epoch_{epoch}.png",
            )

            # train/testセットのシーケンス集合
            train_seq_set = set(train_data_counts_map[bidx].keys())
            test_seq_set = set(test_data_counts_map[bidx].keys())

            plot_top_n_patterns_bar_chart(
                data_count=data_c,
                model_count=model_c,
                top_n=top_n,
                figure_title=fig_title,
                out_png_path=hist_png,
                train_seq_set=train_seq_set,
                test_seq_set=test_seq_set,
            )
    return metrics_by_round


# =====================================================================================
# 4. BetaSchedule & BetaPottsRBM
# =====================================================================================
class BetaSchedule(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        if K <= 2:
            fixed = torch.arange(K, dtype=torch.float32)
            self.register_buffer("fixed_betas", fixed)
        else:
            self.diff_params = nn.Parameter(torch.zeros(K - 2, dtype=torch.float32))
            head = torch.tensor([0.0, 1.0], dtype=torch.float32)
            self.register_buffer("head", head)

    def forward(self) -> torch.Tensor:
        if self.K <= 2:
            return self.fixed_betas
        diffs = F.softplus(self.diff_params)  # (K-2,)
        tail = 1.0 + torch.cumsum(diffs, dim=0)  # (K-2,)
        head = self.head.to(tail.device)
        betas = torch.cat([head, tail], dim=0)  # (K,)
        return betas


class BetaPottsRBM(nn.Module):
    """
    ラウンド毎に別の逆温度βを学習するPotts RBM。
    E系 (W, b_v, b_h) と G系 (U, c_v, b_ht) を組み合わせる。
    - visible: one-hot (D×Q)
    - hidden: h_E (H_beta), h_G (H_G)
    """

    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units: int,
        num_betas: int,
        hidden_units_g: Optional[int] = None,
        reg_lambda: float = 0.0,
        beta_reg_lambda: float = 0.0,
    ):
        """
        Args:
            D: シーケンス長
            Q: カテゴリ数 (通常4)
            hidden_units: E項の隠れユニット数 H_beta
            num_betas: β数 (K)
            hidden_units_g: G項の隠れユニット数 H_G (未指定時は H_beta)
            reg_lambda: E+GパラメータのL2,1正則化λ
            beta_reg_lambda: βスケジュール正則化λ
        """
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.hidden_units_g = hidden_units_g or hidden_units
        self.reg_lambda = reg_lambda
        self.beta_reg_lambda = beta_reg_lambda
        self.num_betas = num_betas
        self.use_E = num_betas > 1  # K>1ならE項を使用

        # scale = 0.5
        scale = 0.1

        # --- E系パラメータ: K>1 で使う。K=1でもダミーで定義し requires_grad=False とする ---
        if self.use_E:
            self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
            self.b_v = nn.Parameter(torch.zeros(D, Q))
            self.b_h = nn.Parameter(-torch.ones(hidden_units))
        else:
            # K=1のときは学習不要だが形を保つためrequires_grad=Falseで定義
            self.W = nn.Parameter(torch.zeros(D, Q, hidden_units), requires_grad=False)
            self.b_v = nn.Parameter(torch.zeros(D, Q), requires_grad=False)
            self.b_h = nn.Parameter(torch.zeros(hidden_units), requires_grad=False)

        # --- G系パラメータ: 常に定義 ---
        self.U = nn.Parameter(torch.randn(D, Q, self.hidden_units_g) * scale)
        self.c_v = nn.Parameter(torch.zeros(D, Q))
        self.b_ht = nn.Parameter(-torch.ones(self.hidden_units_g))

        # βスケジュール
        self.beta_schedule = BetaSchedule(num_betas)

    def sample_h(
        self, v: torch.Tensor, beta_idx: torch.Tensor
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor], Tuple[Optional[torch.Tensor], torch.Tensor]
    ]:
        """
        隠れ層をサンプリングする。
        Args:
            v: (B, D*Q) one-hot入力
            beta_idx: (B,) 各サンプルのβインデックス
        Returns:
            ((h_E, h_G), (p_h_E, p_h_G))
            - h_E: (B, H_beta) or None (K=1の場合)
            - h_G: (B, H_G)
            - p_h_E: (B, H_beta) 活性化確率 or None
            - p_h_G: (B, H_G)
        """
        B = v.size(0)
        device = v.device
        v_flat = v  # (B, D*Q)

        # G項の事前計算
        U2d = self.U.view(self.D * self.Q, self.hidden_units_g)  # (D*Q, H_G)
        lin_G = v_flat @ U2d + self.b_ht  # (B, H_G)
        p_h_G = torch.sigmoid(lin_G)
        h_G = torch.bernoulli(p_h_G)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]  # (B,)
            W2d = self.W.view(self.D * self.Q, self.hidden_units)  # (D*Q, H_beta)
            lin_E = v_flat @ W2d + self.b_h  # (B, H_beta)
            p_h_E = torch.sigmoid(betas.unsqueeze(1) * lin_E)  # (B, H_beta)
            h_E = torch.bernoulli(p_h_E)
        else:
            h_E = None
            p_h_E = None

        return (h_E, h_G), (p_h_E, p_h_G)

    def sample_v(
        self,
        h_pair: Tuple[Optional[torch.Tensor], torch.Tensor],
        beta_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        visible層をサンプリングする。
        Args:
            h_pair: (h_E, h_G)
                - h_E: (B, H_beta) or None
                - h_G: (B, H_G)
            beta_idx: (B,) 各サンプルのβインデックス
        Returns:
            v_out: (B, D*Q) パラメータ付きワンホットサンプル
            probs: (B, D*Q) 各要素のカテゴリ確率
        """
        device = h_pair[1].device
        B = h_pair[1].size(0)

        # G項のロジット
        h_G = h_pair[1]  # (B, H_G)
        U2dT = self.U.permute(2, 0, 1).reshape(
            self.hidden_units_g, self.D * self.Q
        )  # (H_G, D*Q)
        logits_G = h_G @ U2dT  # (B, D*Q)
        cv_flat = self.c_v.view(-1).unsqueeze(0)  # (1, D*Q)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]  # (B,)
            h_E = h_pair[0]  # (B, H_beta)
            W2dT = self.W.permute(2, 0, 1).reshape(
                self.hidden_units, self.D * self.Q
            )  # (H_beta, D*Q)
            logits_beta = h_E @ W2dT  # (B, D*Q)
            bv_flat = self.b_v.view(-1).unsqueeze(0)  # (1, D*Q)
            logits = betas.unsqueeze(1) * (logits_beta + bv_flat) + (logits_G + cv_flat)
        else:
            logits = logits_G + cv_flat  # (B, D*Q)

        # 各位置ごとにソフトマックス→ワンホットサンプリング
        logits_2d = logits.view(B * self.D, self.Q)  # (B*D, Q)
        probs = F.softmax(logits_2d, dim=1)  # (B*D, Q)
        cat = torch.multinomial(probs, 1)  # (B*D, 1)
        oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)  # (B*D, Q)
        v_out = oh.view(B, self.D * self.Q)
        return v_out, probs.view(B, self.D * self.Q)

    def forward(
        self, v: torch.Tensor, beta_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        1ステップCD: visible -> hidden -> visible_recon
        Args:
            v: (B, D*Q) one-hot
            beta_idx: (B,) 各サンプルのβインデックス
        Returns:
            v_recon: (B, D*Q) サンプルされたvisible
            p_v: (B, D*Q) 出力確率
        """
        beta_idx = beta_idx.long().to(v.device)
        (h_E, h_G), _ = self.sample_h(v, beta_idx)
        v_recon, p_v = self.sample_v((h_E, h_G), beta_idx)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        """
        自由エネルギーを計算。
        E項 (K>1): β·(v·b_v) + Σ_j softplus(β·(vW + b_h))
        G項: (v·c_v) + Σ_j softplus(vU + b_ht)
        Args:
            v: (B, D*Q) one-hot
            beta_idx: (B,) βインデックス
        Returns:
            Tensor (B,) 各サンプルの自由エネルギー
        """
        B = v.size(0)
        device = v.device
        v3d = v.view(B, self.D, self.Q)  # (B, D, Q)

        # G項の可視バイアス
        vbias_G = (v3d * self.c_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)
        # G項の隠れエネルギー
        v_flat = v  # (B, D*Q)
        U2d = self.U.view(self.D * self.Q, self.hidden_units_g)  # (D*Q, H_G)
        lin_G = v_flat @ U2d + self.b_ht  # (B, H_G)
        hidden_G = F.softplus(lin_G).sum(dim=1)  # (B,)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]  # (B,)
            # E項の可視バイアス
            vbias_E = (v3d * self.b_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)
            # E項の隠れエネルギー
            W2d = self.W.view(self.D * self.Q, self.hidden_units)  # (D*Q, H_beta)
            lin_beta = v_flat @ W2d + self.b_h  # (B, H_beta)
            hidden_beta = F.softplus(betas.unsqueeze(1) * lin_beta).sum(dim=1)  # (B,)
            return -(betas * vbias_E + hidden_beta + vbias_G + hidden_G)
        else:
            return -(vbias_G + hidden_G)

    def l2_1_regularization(self) -> torch.Tensor:
        """
        WとUのL2,1正則化。K=1のときはUのみ。
        """
        reg = torch.tensor(0.0, device=self.U.device)
        if self.use_E:
            W_abs = self.W.abs()  # (D, Q, H_beta)
            reg += (W_abs.sum(dim=(0, 1)) ** 2).sum()
        U_abs = self.U.abs()  # (D, Q, H_G)
        reg += (U_abs.sum(dim=(0, 1)) ** 2).sum()
        return 0.5 * self.reg_lambda * reg

    def beta_all_regularization(self) -> torch.Tensor:
        """
        βスケジュールの正則化:
        β0からの差の二乗和に対してλをかける。K=1のときは0返却。
        """
        if self.beta_reg_lambda <= 0 or not self.use_E:
            return torch.tensor(0.0, device=self.U.device)
        all_betas = self.beta_schedule().to(self.U.device)  # (K,)
        diff = all_betas - all_betas[0]  # (K,)
        return self.beta_reg_lambda * (diff**2).sum()

    def regularization_loss(self) -> torch.Tensor:
        return self.l2_1_regularization() + self.beta_all_regularization()


def compute_loss(
    rbm: BetaPottsRBM,
    v0: torch.Tensor,
    bidx0: torch.Tensor,
    vk: torch.Tensor,
    bidxk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CD-k損失 (βE+G):
    CD = <F(v0)> - <F(vk)> + 正則化
    Args:
        rbm: BetaPottsRBM
        v0: (B, D*Q) 元データ
        bidx0: (B,) 元データのβインデックス
        vk: (B, D*Q) 負サンプル
        bidxk: (B,) 負サンプルのβインデックス
    Returns:
        total_loss: CD + 正則化 (scalar Tensor)
        F0: <F(v0)> (detach)
        Fk: <F(vk)> (detach)
    """
    F0 = rbm.free_energy(v0, bidx0).mean()
    Fk = rbm.free_energy(vk, bidxk).mean()
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    total = cd_val + reg_val
    return total, F0.detach(), Fk.detach()


# =====================================================================================
# 5. 評価関数群: 再構成誤差・疑似尤度・分布比較・可視化ユーティリティ
# =====================================================================================


@torch.no_grad()
def reconstruction_error(
    rbm: BetaPottsRBM,
    v_batch: torch.Tensor,
    bidx_batch: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    (改訂版) PottsRBM の再構成誤差 (カテゴリ不一致率) を GPU 上で完結して計算。
    Args:
        rbm: BetaPottsRBM
        v_batch: (B, D*Q) one-hot（すでに GPU 上にある前提）
        bidx_batch: (B,) βインデックス（同じく GPU 上）
        reduction: "none"/"sum"/"mean"
    Returns:
        Tensor or float（すべて GPU 上で計算し、最終的な .item() 以外は CPU へ移しません）
    """
    rbm.eval()
    # B = バッチサイズ, D = シーケンス長, Q = 核酸カテゴリ数
    B = v_batch.size(0)
    D = rbm.D
    Q = rbm.Q

    # (1) 隠れ層サンプリング
    (h_E, h_G), _ = rbm.sample_h(v_batch, bidx_batch)
    # (2) 可視層再構成サンプリング
    v_recon, _ = rbm.sample_v((h_E, h_G), bidx_batch)

    # (3) 元と再構成を (B, D, Q) に変換して、argmax でカテゴリに
    v3d = v_batch.view(B, D, Q)  # (B, D, Q) on GPU
    vrec3d = v_recon.view(B, D, Q)  # (B, D, Q) on GPU
    orig_cat = v3d.argmax(dim=2)  # (B, D) on GPU
    recon_cat = vrec3d.argmax(dim=2)  # (B, D) on GPU

    # (4) ミスマッチ率を算出
    mismatches = (orig_cat != recon_cat).float()  # (B, D) on GPU
    per_seq = mismatches.mean(dim=1)  # (B,) on GPU

    # (5) reduction を適用
    if reduction == "none":
        return per_seq  # Tensor on GPU
    elif reduction == "sum":
        return per_seq.sum()  # Tensor on GPU
    elif reduction == "mean":
        return per_seq.mean()  # Tensor(scalar) on GPU
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


@torch.no_grad()
def reconstruction_error_single(
    rbm: SingleBetaRBM, v_batch: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """
    (改訂版) SingleBetaRBM の再構成誤差を GPU 上で完結して計算。
    Args:
        rbm: SingleBetaRBM
        v_batch: (B, D*Q) one-hot（すでに GPU 上にある前提）
        reduction: "none"/"sum"/"mean"
    Returns:
        Tensor or float（すべて GPU 上で計算し、最終的な .item() 以外は CPU へ移しません）
    """
    rbm.eval()
    B = v_batch.size(0)
    D = rbm.D
    Q = rbm.Q

    # 1) 隠れ層サンプリング（GPU 上で完結）
    h, _ = rbm.sample_h(v_batch)  # h: (B, H), on GPU

    # 2) 可視層を再構成サンプリング
    v_recon, _ = rbm.sample_v(h)  # v_recon: (B, D*Q), on GPU

    # 3) (B, D, Q) にリシェイプしてカテゴリを取得
    v3d = v_batch.view(B, D, Q)  # (B, D, Q), on GPU
    vrec3d = v_recon.view(B, D, Q)  # (B, D, Q), on GPU
    orig_cat = v3d.argmax(dim=2)  # (B, D), on GPU
    recon_cat = vrec3d.argmax(dim=2)  # (B, D), on GPU

    # 4) ミスマッチ率
    mismatches = (orig_cat != recon_cat).float()  # (B, D), on GPU
    per_seq = mismatches.mean(dim=1)  # (B,), on GPU

    # 5) reduction を適用して返却
    if reduction == "none":
        return per_seq  # Tensor on GPU
    elif reduction == "sum":
        return per_seq.sum()  # Tensor on GPU
    elif reduction == "mean":
        return per_seq.mean()  # Tensor(scalar) on GPU
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


@torch.no_grad()
def compute_pseudo_likelihood_incr(
    rbm: BetaPottsRBM,
    v_batch: torch.Tensor,
    bidx_batch: torch.Tensor,
    single_random_site: bool = True,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """
    (-)log-疑似尤度をベクトル化して計算。（BetaPottsRBM用）
    Args:
        rbm: BetaPottsRBM
        v_batch: (B, D*Q) one-hot
        bidx_batch: (B,) βインデックス
        single_random_site: Trueなら各サンプル1サイトのみランダム選択、Falseなら全サイトで平均
        reduction: "none"/"sum"/"mean"
    Returns:
        Tensor or float
    """
    rbm.eval()
    B = v_batch.size(0)
    D = rbm.D
    Q = rbm.Q
    H_beta = rbm.hidden_units
    H_G = rbm.hidden_units_g
    device = v_batch.device

    # 1) 事前計算：元のエネルギー構成要素
    v3d = v_batch.view(B, D, Q)  # (B, D, Q)
    all_betas = rbm.beta_schedule().to(device)  # (K,)
    betas = all_betas[bidx_batch]  # (B,)

    # E項の線形項
    W2d_beta = rbm.W.view(D * Q, H_beta)
    lin_h_orig = v_batch @ W2d_beta + rbm.b_h  # (B, H_beta)
    vbias_orig = (v3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

    # G項の線形項
    U2d = rbm.U.view(D * Q, H_G)
    lin_h_G_orig = v_batch @ U2d + rbm.b_ht  # (B, H_G)
    vbias_G_orig = (v3d * rbm.c_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

    # 2) サイト選択
    if single_random_site:
        sites = torch.randint(0, D, (B,), device=device)  # (B,)
        rep = 1
    else:
        sites = torch.arange(D, device=device).repeat(B)  # (B*D,)
        rep = D

    B_eff = B * rep
    # 3) バッチを rep 回展開
    betas_eff = betas.repeat_interleave(rep)  # (B_eff,)
    vbias_eff = vbias_orig.repeat_interleave(rep)  # (B_eff,)
    vbias_G_eff = vbias_G_orig.repeat_interleave(rep)  # (B_eff,)
    lin_h_eff = lin_h_orig.repeat_interleave(rep, dim=0)  # (B_eff, H_beta)
    lin_h_G_eff = lin_h_G_orig.repeat_interleave(rep, dim=0)  # (B_eff, H_G)

    # 4) サイトごとのパラメータ取得
    W_site = rbm.W[sites]  # (B_eff, Q, H_beta)
    U_site = rbm.U[sites]  # (B_eff, Q, H_G)
    b_site = rbm.b_v[sites]  # (B_eff, Q)
    c_site = rbm.c_v[sites]  # (B_eff, Q)

    # 5) 各サンプルの真のカテゴリインデックス
    v3d_flat = v3d.repeat_interleave(rep, dim=0)  # (B_eff, D, Q)
    true_onehot = v3d_flat[torch.arange(B_eff, device=device), sites]  # (B_eff, Q)
    k_idx = true_onehot.argmax(dim=1)  # (B_eff,)

    # 6) Δパラメータを算出 (E項)
    idx_W = k_idx.view(-1, 1, 1).expand(-1, 1, H_beta)  # (B_eff, 1, H_beta)
    delta_bv_beta = b_site - b_site.gather(1, k_idx.unsqueeze(1))  # (B_eff, Q)
    delta_W_beta = W_site - W_site.gather(1, idx_W)  # (B_eff, Q, H_beta)

    # 7) Δパラメータを算出 (G項)
    idx_U = k_idx.view(-1, 1, 1).expand(-1, 1, H_G)  # (B_eff, 1, H_G)
    delta_cv = c_site - c_site.gather(1, k_idx.unsqueeze(1))  # (B_eff, Q)
    delta_U = U_site - U_site.gather(1, idx_U)  # (B_eff, Q, H_G)

    # 8) E_beta の計算
    lin_term_beta = lin_h_eff.unsqueeze(1) + delta_W_beta  # (B_eff, Q, H_beta)
    hidden_beta = F.softplus(betas_eff.view(-1, 1, 1) * lin_term_beta).sum(
        dim=2
    )  # (B_eff, Q)
    Ebeta = -(
        betas_eff.view(-1, 1) * (vbias_eff.view(-1, 1) + delta_bv_beta) + hidden_beta
    )  # (B_eff, Q)

    # 9) E_G の計算
    lin_term_G = lin_h_G_eff.unsqueeze(1) + delta_U  # (B_eff, Q, H_G)
    hidden_G = F.softplus(lin_term_G).sum(dim=2)  # (B_eff, Q)
    Eg = -((vbias_G_eff.view(-1, 1) + delta_cv) + hidden_G)  # (B_eff, Q)

    # 10) 総エネルギー
    E = Ebeta + Eg  # (B_eff, Q)

    # 11) -E をカテゴリで正規化し、真カテゴリの対数確率を取り出す
    logp = F.log_softmax(-E, dim=1)  # (B_eff, Q)
    logp_true = logp[torch.arange(B_eff, device=device), k_idx]  # (B_eff,)

    # 12) per-sampleの-Log PL
    if single_random_site:
        per_sample = -logp_true  # (B_eff == B,)
    else:
        per_sample = -logp_true.view(B, D).mean(dim=1)  # (B,)

    if reduction == "none":
        return per_sample
    elif reduction == "sum":
        return per_sample.sum()
    elif reduction == "mean":
        return per_sample.mean()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


@torch.no_grad()
def compute_pseudo_likelihood_incr_single(
    rbm: SingleBetaRBM,
    v_batch: torch.Tensor,
    single_random_site: bool = True,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """
    SingleBetaRBM用: 1サイト (または全サイト) 近似 -logPL。
    Args:
        rbm: SingleBetaRBM
        v_batch: (B, D*Q) one-hot
        single_random_site: Trueならランダム1サイト、Falseなら全サイト
        reduction: "none"/"sum"/"mean"
    Returns:
        Tensor or float
    """
    rbm.eval()
    B = v_batch.size(0)
    D = rbm.D
    Q = rbm.Q
    H = rbm.hidden_units
    device = v_batch.device

    v3d = v_batch.view(B, D, Q)  # (B, D, Q)
    v_flat = v_batch  # (B, D*Q)
    W2d = rbm.W.view(D * Q, H)  # (D*Q, H)
    h_lin = v_flat @ W2d + rbm.b_h  # (B, H)
    vbias = (v3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

    if single_random_site:
        sites = torch.randint(0, D, (B,), device=device)  # (B,)
        rep = 1
    else:
        sites = torch.arange(D, device=device).repeat(B)  # (B*D,)
        rep = D

    B_eff = B * rep
    batch_idx = torch.arange(B, device=device).repeat_interleave(rep)  # (B_eff,)
    sites_eff = sites  # (B_eff,)

    h_lin_eff = h_lin.repeat_interleave(rep, dim=0)  # (B_eff, H)
    vbias_eff = vbias.repeat_interleave(rep)  # (B_eff,)

    W_site = rbm.W[sites_eff]  # (B_eff, Q, H)
    b_site = rbm.b_v[sites_eff]  # (B_eff, Q)

    v3d_flat = v3d.repeat_interleave(rep, dim=0)  # (B_eff, D, Q)
    true_onehot = v3d_flat[torch.arange(B_eff, device=device), sites_eff]  # (B_eff, Q)
    k_idx = true_onehot.argmax(dim=1)  # (B_eff,)

    delta_bv = b_site - b_site.gather(1, k_idx.unsqueeze(1))  # (B_eff, Q)
    idx_W = k_idx.view(-1, 1, 1).expand(-1, 1, H)  # (B_eff, 1, H)
    delta_W = W_site - W_site.gather(1, idx_W)  # (B_eff, Q, H)

    new_lin = h_lin_eff.unsqueeze(1) + delta_W  # (B_eff, Q, H)
    hidden_term = F.softplus(new_lin).sum(dim=2)  # (B_eff, Q)

    logits = vbias_eff.view(-1, 1) + delta_bv + hidden_term  # (B_eff, Q)
    logp = F.log_softmax(logits, dim=1)  # (B_eff, Q)
    logp_true = logp[torch.arange(B_eff, device=device), k_idx]  # (B_eff,)

    if single_random_site:
        per_seq = -logp_true  # (B_eff == B,)
    else:
        per_seq = -logp_true.view(B, D).mean(dim=1)  # (B,)

    if reduction == "none":
        return per_seq
    elif reduction == "sum":
        return per_seq.sum()
    elif reduction == "mean":
        return per_seq.mean()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def compute_distribution_metrics(
    data_count: torch.Tensor, model_count: torch.Tensor, eps: float = 1e-12
) -> Dict[str, float]:
    """
    data_count, model_count: Tensor shape = (M,), 各シーケンスごとの生カウント（read_counts や
    モデルサンプル数）。dtype は torch.float32（あるいは torch.float64）でも可。

    ここでは、まずピュアな確率分布 p, q を作り、
    その後 ε を足して再正規化を行う手順に変更しました。これにより、
    p と q が完全に disjoint（重ならない）場合でも L2 が sqrt(2)≒1.414、
    L1 が 2.0、KL が十分大きい値を返すようになります。

    具体的には：
      1) 生カウントから p_raw = data_count / sum(data_count) を作る
      2) 生カウントから q_raw = model_count / sum(model_count) を作る
      3) p = p_raw + eps, q = q_raw + eps
      4) p = p / p.sum(), q = q / q.sum()
      5) L1, L2, KL(p||q), JS を計算して返却
    """
    device = data_count.device

    # 1) 生カウントを float64 に変換し、正規化して確率分布を作成
    data_vals = data_count.to(device=device, dtype=torch.float64)
    model_vals = model_count.to(device=device, dtype=torch.float64)

    sum_data = data_vals.sum()
    sum_model = model_vals.sum()
    # もしどちらかが完全にゼロなら、わずかな eps を入れて分布を作る
    if sum_data.item() <= 0:
        # 全数ゼロなら、均等分布を仮定
        M = data_vals.numel()
        p_raw = torch.ones(M, dtype=torch.float64, device=device) / M
    else:
        p_raw = data_vals / sum_data

    if sum_model.item() <= 0:
        M = model_vals.numel()
        q_raw = torch.ones(M, dtype=torch.float64, device=device) / M
    else:
        q_raw = model_vals / sum_model

    # 2) ε を足して再正規化
    p = p_raw + eps
    q = q_raw + eps
    p = p / p.sum()
    q = q / q.sum()

    # 3) p, q の差から L1, L2 を計算
    diff = p - q
    L1 = diff.abs().sum().item()
    L2 = torch.sqrt((diff * diff).sum()).item()

    # 4) KL divergence (p||q)
    #    p, q はすでにすべての要素が >= eps のため mask は全て True
    #    とはいえ念のため数値安定性を確保するために mask を残します
    mask_pq = (p > 0) & (q > 0)
    KL_pq = (p[mask_pq] * torch.log(p[mask_pq] / q[mask_pq])).sum().item()

    # 5) Jensen-Shannon divergence
    m = 0.5 * (p + q)
    mask_pm = (p > 0) & (m > 0)
    mask_qm = (q > 0) & (m > 0)
    KL_pm = (p[mask_pm] * torch.log(p[mask_pm] / m[mask_pm])).sum().item()
    KL_qm = (q[mask_qm] * torch.log(q[mask_qm] / m[mask_qm])).sum().item()
    JS = 0.5 * (KL_pm + KL_qm)

    return {"L1": L1, "L2": L2, "KL": KL_pq, "JS": JS}


def top_n_patterns_from_counts(
    counts: torch.Tensor, id_to_seq: List[str], top_n: int
) -> List[Tuple[str, float]]:
    """
    counts: (M,) Tensor、id_to_seq: seq_id->文字列 のマッピング、
    top_n: 上位件数。
    戻り値: [(seq_str, count), ...] (降順)
    """
    M = counts.size(0)
    if M == 0:
        return []
    if counts.numel() <= top_n:
        vals, idxs = torch.sort(counts, descending=True)
        idxs = idxs[:top_n]
        vals = vals[:top_n]
    else:
        vals, idxs = torch.topk(counts, top_n, largest=True)
    result = []
    idxs_cpu = idxs.cpu().tolist()
    vals_cpu = vals.cpu().tolist()
    for seq_id, cnt in zip(idxs_cpu, vals_cpu):
        seq_str = id_to_seq[seq_id]
        result.append((seq_str, float(cnt)))
    return result


def compute_beta_metrics(rbm, loader, device, bidx, cd_k=1):
    """BetaPottsRBM用: CD Loss, Reconstruction Error, -LogPL を計算"""
    rbm.eval()
    sum_loss = sum_recon = sum_pl = cnt = 0.0
    for v_batch, _, _, _ in loader:
        B = v_batch.size(0)
        v = v_batch.to(device)
        b = torch.full((B,), bidx, device=device, dtype=torch.long)
        # CD Loss
        vneg, _ = rbm(v, b)
        loss, _, _ = compute_loss(rbm, v, b, vneg, b)
        sum_loss += loss.item() * B
        # 再構成誤差
        err = reconstruction_error(rbm, v, b, reduction="mean")
        sum_recon += err.item() * B
        # 負の対数尤度
        pl = compute_pseudo_likelihood_incr(
            rbm, v, b, single_random_site=True, reduction="mean"
        )
        sum_pl += pl.item() * B
        cnt += B
    if cnt == 0:
        return 0.0, 0.0, 0.0
    return sum_loss / cnt, sum_recon / cnt, sum_pl / cnt


def print_top_n_patterns(
    data_counts,
    model_counts,
    id_to_seq: List[str],
    top_n: int = 10,
    out_file: Optional[str] = None,
):
    """
    data_counts/model_counts: (M,) Tensor
    id_to_seq: seq_id->文字列
    top_n: 上位何件を表示
    out_file: None なら標準出力、文字列ならファイルに追記モードで出力
    """
    if isinstance(data_counts, dict):
        data_counts = torch.tensor(
            [data_counts.get(seq, 0.0) for seq in id_to_seq], dtype=torch.float32
        )
    if isinstance(model_counts, dict):
        model_counts = torch.tensor(
            [model_counts.get(seq, 0.0) for seq in id_to_seq], dtype=torch.float32
        )

    data_counts = data_counts.cpu()
    model_counts = model_counts.cpu()
    total_data = data_counts.sum().item()
    total_model = model_counts.sum().item()

    top_data = top_n_patterns_from_counts(data_counts, id_to_seq, top_n)
    lines = [f"[Top {top_n} by Data freq]"]
    seq_to_id = {s: i for i, s in enumerate(id_to_seq)}
    for seq_str, c_d in top_data:
        seq_id = seq_to_id[seq_str]
        c_m = model_counts[seq_id].item()
        rate_d = (c_d / (total_data + 1e-12)) * 100
        rate_m = (c_m / (total_model + 1e-12)) * 100
        lines.append(
            f"  {seq_str}, data={c_d:.2f} ({rate_d:.2f}%), model={c_m:.2f} ({rate_m:.2f}%)"
        )
    output_str = "\n".join(lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str, end="")


def print_top_n_patterns_by_model(
    model_counts,
    data_counts,
    id_to_seq: List[str],
    top_n: int = 10,
    out_file: Optional[str] = None,
):
    """
    model_counts/data_counts: (M,) Tensor
    id_to_seq: seq_id->文字列
    top_n: 上位何件を表示
    out_file: None なら標準出力、文字列ならファイルに追記モードで出力
    """
    if isinstance(data_counts, dict):
        data_counts = torch.tensor(
            [data_counts.get(seq, 0.0) for seq in id_to_seq],
            dtype=torch.float32,
        )
    if isinstance(model_counts, dict):
        model_counts = torch.tensor(
            [model_counts.get(seq, 0.0) for seq in id_to_seq],
            dtype=torch.float32,
        )

    model_counts = model_counts.cpu()
    data_counts = data_counts.cpu()
    total_model = model_counts.sum().item()
    total_data = data_counts.sum().item()

    top_model = top_n_patterns_from_counts(model_counts, id_to_seq, top_n)
    lines = [f"[Top {top_n} by Model freq]"]
    seq_to_id = {s: i for i, s in enumerate(id_to_seq)}
    for seq_str, c_m in top_model:
        seq_id = seq_to_id[seq_str]
        c_d = data_counts[seq_id].item()
        rate_m = (c_m / (total_model + 1e-12)) * 100
        rate_d = (c_d / (total_data + 1e-12)) * 100
        lines.append(
            f"  {seq_str}, model={c_m:.2f} ({rate_m:.2f}%), data={c_d:.2f} ({rate_d:.2f}%)"
        )
    output_str = "\n".join(lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str, end="")


def plot_top_n_patterns_bar_chart(
    data_count: Dict[str, float],
    model_count: Dict[str, float],
    top_n: int,
    figure_title: str,
    out_png_path: str,
    train_seq_set: Set[str],
    test_seq_set: Set[str],
):
    """
    data_count/model_count: { seq_str: count, ... }
    - 左パネル: Dataで上位 top_n
    - 右パネル: Modelで上位 top_n
    x軸ラベルを train/test/other で色分け
    """
    total_data = sum(data_count.values())
    total_model = sum(model_count.values())
    eps = 1e-12

    # 1. Dataでtop_n
    sorted_by_data = sorted(data_count.items(), key=lambda x: x[1], reverse=True)
    top_data = sorted_by_data[:top_n]

    labels_data_side = []
    freq_data_side_data = []
    freq_data_side_model = []
    for seq, c_d in top_data:
        c_m = model_count.get(seq, 0.0)
        rate_d = 100.0 * c_d / (total_data + eps)
        rate_m = 100.0 * c_m / (total_model + eps)
        labels_data_side.append(seq)
        freq_data_side_data.append(rate_d)
        freq_data_side_model.append(rate_m)

    # 2. Modelでtop_n
    sorted_by_model = sorted(model_count.items(), key=lambda x: x[1], reverse=True)
    top_model = sorted_by_model[:top_n]

    labels_model_side = []
    freq_model_side_data = []
    freq_model_side_model = []
    for seq, c_m in top_model:
        c_d = data_count.get(seq, 0.0)
        rate_d = 100.0 * c_d / (total_data + eps)
        rate_m = 100.0 * c_m / (total_model + eps)
        labels_model_side.append(seq)
        freq_model_side_data.append(rate_d)
        freq_model_side_model.append(rate_m)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax_left, ax_right = axes
    width = 0.4

    # 左: Data側 top_n
    x_left = np.arange(len(labels_data_side))
    ax_left.bar(
        x_left - width / 2,
        freq_data_side_data,
        width,
        label="Data(%)",
        alpha=0.7,
        color="tab:blue",
    )
    ax_left.bar(
        x_left + width / 2,
        freq_data_side_model,
        width,
        label="Model(%)",
        alpha=0.7,
        color="tab:orange",
    )
    ax_left.set_xticks(x_left)
    xtick_objs_left = ax_left.set_xticklabels(labels_data_side, rotation=90, fontsize=6)
    for lbl_obj, seq in zip(xtick_objs_left, labels_data_side):
        if seq in train_seq_set:
            lbl_obj.set_color("blue")
        elif seq in test_seq_set:
            lbl_obj.set_color("red")
        else:
            lbl_obj.set_color("grey")
    ax_left.set_ylabel("Frequency (%)")
    ax_left.set_title(f"Top {top_n} by Data freq")
    ax_left.legend()
    ax_left.grid(True)

    # 右: Model側 top_n
    x_right = np.arange(len(labels_model_side))
    ax_right.bar(
        x_right - width / 2,
        freq_model_side_data,
        width,
        label="Data(%)",
        alpha=0.7,
        color="tab:blue",
    )
    ax_right.bar(
        x_right + width / 2,
        freq_model_side_model,
        width,
        label="Model(%)",
        alpha=0.7,
        color="tab:orange",
    )
    ax_right.set_xticks(x_right)
    xtick_objs_right = ax_right.set_xticklabels(
        labels_model_side, rotation=90, fontsize=6
    )
    for lbl_obj, seq in zip(xtick_objs_right, labels_model_side):
        if seq in train_seq_set:
            lbl_obj.set_color("blue")
        elif seq in test_seq_set:
            lbl_obj.set_color("red")
        else:
            lbl_obj.set_color("grey")
    ax_right.set_ylabel("Frequency (%)")
    ax_right.set_title(f"Top {top_n} by Model freq")
    ax_right.legend()
    ax_right.grid(True)

    fig.suptitle(figure_title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_png_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved histogram for top {top_n} patterns => {out_png_path}")


def sample_from_rbm(
    rbm: BetaPottsRBM,
    beta_idx: int,
    num_samples: int = 1000,
    burn_in: int = 50,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    BetaPottsRBM からGibbsサンプリングで可視層サンプルを生成。
    Args:
        rbm: BetaPottsRBM
        beta_idx: int (βのインデックス)
        num_samples: サンプル数
        burn_in: バーンインステップ数
        device: デバイス
    Returns:
        Tensor (num_samples, D, Q)
    """
    rbm.eval()
    D, Q = rbm.D, rbm.Q
    # 初期可視層をランダムone-hotで生成
    cat_idx = torch.randint(Q, (num_samples, D), device=device)  # (N, D)
    init_v3d = F.one_hot(cat_idx, num_classes=Q).float()  # (N, D, Q)
    v_samp = init_v3d.view(num_samples, D * Q)  # (N, D*Q)

    beta_tensor = torch.full((num_samples,), beta_idx, device=device, dtype=torch.long)
    with torch.no_grad():
        for _ in range(burn_in):
            v_samp, _ = rbm(v_samp, beta_tensor)

    return v_samp.view(num_samples, D, Q)  # (N, D, Q)


def sample_from_single_rbm(
    rbm: SingleBetaRBM,
    num_samples: int = 1000,
    burn_in: int = 50,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    SingleBetaRBM からGibbsサンプリングで可視層サンプルを生成。
    Args:
        rbm: SingleBetaRBM
        num_samples: サンプル数
        burn_in: バーンインステップ数
        device: デバイス
    Returns:
        Tensor (num_samples, D, Q)
    """
    rbm.eval()
    D, Q = rbm.D, rbm.Q
    cat_idx = torch.randint(Q, (num_samples, D), device=device)
    init_v3d = F.one_hot(cat_idx, num_classes=Q).float()  # (N, D, Q)
    v_samp = init_v3d.view(num_samples, D * Q)  # (N, D*Q)

    with torch.no_grad():
        for _ in range(burn_in):
            v_samp, _ = rbm(v_samp)

    return v_samp.view(num_samples, D, Q)  # (N, D, Q)


def compute_free_energy_for_loader_singleRBM(
    rbm: SingleBetaRBM,
    data_loader: DataLoader,
    device: torch.device,
    max_samples: int = 1000,
) -> List[float]:
    """
    DataLoader から最大 max_samples 件を取り、自由エネルギーを計算してリスト返却。
    Args:
        rbm: SingleBetaRBM
        data_loader: DataLoader yielding (v_batch, _) on CPU
        device: torch.device
        max_samples: 上限サンプル数
    Returns:
        List[float] (最大 max_samples)
    """
    rbm.eval()
    energies = []
    cnt = 0
    with torch.no_grad():
        for v_batch, _, _, _ in data_loader:
            B = v_batch.size(0)
            v_batch = v_batch.to(device)
            fe = rbm.free_energy(v_batch)  # (B,)
            energies.append(fe)
            cnt += B
            if cnt >= max_samples:
                break

    if not energies:
        return []
    fe_all = torch.cat(energies, dim=0)  # (>= max_samples,)
    fe_sel = fe_all[:max_samples]  # (max_samples,)
    return fe_sel.cpu().tolist()


def compute_free_energy_for_random_data_singleRBM(
    rbm: SingleBetaRBM,
    D: int,
    Q: int,
    device: torch.device,
    num_samples: int = 1000,
) -> List[float]:
    """
    ランダム可視状態で自由エネルギーを計算 (SingleBetaRBM版)。
    Args:
        rbm: SingleBetaRBM
        D, Q: shape info
        device: torch.device
        num_samples: サンプル数
    Returns:
        List[float]
    """
    rbm.eval()
    with torch.no_grad():
        cat_idx = torch.randint(0, Q, (num_samples, D), device=device)
        v_rand = F.one_hot(cat_idx, num_classes=Q).float().view(num_samples, D * Q)
        fe = rbm.free_energy(v_rand)  # (num_samples,)
    return fe.cpu().tolist()


def compute_free_energy_for_loader_by_beta_subset(
    rbm: BetaPottsRBM,
    data_loader: DataLoader,
    device: torch.device,
    max_samples_per_beta: int = 1000,
) -> Dict[int, List[float]]:
    """
    BetaPottsRBM の各βインデックスごとに自由エネルギーを max_samples_per_beta 件だけ収集して返す。
    Args:
        rbm: BetaPottsRBM
        data_loader: DataLoader yielding (v_batch, bidx_batch) on CPU
        device: torch.device
        max_samples_per_beta: 各βあたりの上限サンプル数
    Returns:
        { bidx: [fe1, fe2, ...], ... }
    """
    rbm.eval()
    fe_list = []
    bidx_list = []

    with torch.no_grad():
        for v_batch, bidx_batch, _, _ in data_loader:
            # ← ここで必ず同じ device に乗せる
            v_batch = v_batch.to(device)
            bidx_batch = bidx_batch.to(device)
            fe = rbm.free_energy(v_batch, bidx_batch)  # (B,)
            fe_list.append(fe)
            bidx_list.append(bidx_batch)

    if not fe_list:
        return {}

    fe_all = torch.cat(fe_list, dim=0)  # (N_all,)
    bidx_all = torch.cat(bidx_list, dim=0)  # (N_all,)

    fe_cpu = fe_all.cpu().numpy()
    bidx_cpu = bidx_all.cpu().numpy()

    energies_by_beta: Dict[int, List[float]] = defaultdict(list)
    for bidx, fe_val in zip(bidx_cpu.tolist(), fe_cpu.tolist()):
        if len(energies_by_beta[bidx]) < max_samples_per_beta:
            energies_by_beta[bidx].append(fe_val)
    return energies_by_beta


def compute_free_energy_for_random_data_by_beta(
    rbm: BetaPottsRBM,
    num_samples: int,
    D: int,
    Q: int,
    bidx: int,
    device: torch.device,
) -> List[float]:
    """
    ランダム可視状態で自由エネルギーを計算 (BetaPottsRBM版)。
    Args:
        rbm: BetaPottsRBM
        num_samples: サンプル数
        D, Q: パラメータ
        bidx: βインデックス
        device: torch.device
    Returns:
        List[float]
    """
    rbm.eval()
    with torch.no_grad():
        cat_idx = torch.randint(0, Q, (num_samples, D), device=device)
        v_rand3d = F.one_hot(cat_idx, num_classes=Q).float()
        v_rand = v_rand3d.view(num_samples, D * Q)
        bidx_t = torch.full((num_samples,), bidx, device=device, dtype=torch.long)
        fe = rbm.free_energy(v_rand, bidx_t)  # (num_samples,)
    return fe.cpu().tolist()


def build_data_counts_map_gpu(
    dataset: RnaSeqBetaDataset,
    round_list: List[int],
    indices: List[int],
    device: torch.device,
) -> torch.Tensor:
    """
    GPU上でデータ分布: 各ラウンドごとに全ユニークシーケンス (M_all) に対して read_counts を集計し、
    Tensor shape = (num_betas, M_all) を返す。
    Args:
        dataset: RnaSeqBetaDataset インスタンス
        round_list: ラウンドの実際の番号リスト (例: [1,2,3,…])
        indices: 集計対象のインデックスリスト (Datasetのインデックス、全データなら list(range(len(dataset))))
        device: torch.device
    Returns:
        Tensor (num_betas, M_all)
    """
    num_betas = len(round_list)
    M_all = dataset.num_seqs
    idx_list = []
    bidx_list = []
    rc_list = []
    for i in indices:
        _, bidx, rc, seq_id = dataset.get_full_record(i)
        idx_list.append(seq_id)
        bidx_list.append(bidx)
        rc_list.append(rc)
    if len(idx_list) == 0:
        return torch.zeros((num_betas, M_all), device=device, dtype=torch.float32)
    seqid_t = torch.tensor(idx_list, dtype=torch.long, device=device)  # (N,)
    bidx_t = torch.tensor(bidx_list, dtype=torch.long, device=device)  # (N,)
    rc_t = torch.tensor(rc_list, dtype=torch.float32, device=device)  # (N,)
    data_counts_map = torch.zeros(
        (num_betas, M_all), device=device, dtype=torch.float32
    )
    data_counts_map.index_put_((bidx_t, seqid_t), rc_t, accumulate=True)
    return data_counts_map


def onehot_to_rna_seq(v3d: torch.Tensor) -> str:
    """
    (D, Q) one-hot Tensor から文字列に変換。
    Args:
        v3d: Tensor of shape (D, Q) one-hot
    Returns:
        RNAシーケンス文字列
    """
    inds = v3d.argmax(dim=1).cpu().tolist()
    mapping = {0: "A", 1: "C", 2: "G", 3: "U"}
    return "".join(mapping[i] for i in inds)


def print_distribution_comparison(
    rbm: BetaPottsRBM,
    data_counts_map: torch.Tensor,
    round_list: List[int],
    output_file: str,
    samples_per_round: int,
    device: torch.device,
    top_n: int,
    epoch: int,
    train_data_counts_map: torch.Tensor,
    test_data_counts_map: torch.Tensor,
    id_to_seq: List[str],
    dataset: RnaSeqBetaDataset,
) -> List[Dict[str, float]]:
    """
    - data_counts_map: Tensor (num_betas, M_all)
    - train_data_counts_map/test_data_counts_map: Tensor (num_betas, M_all)
    - id_to_seq: seq_id->文字列マッピング
    - dataset: RnaSeqBetaDataset
    各ラウンドごとに:
      1) モデルからサンプリングしモデル頻度を集計
      2) top_nパターン比較
      3) 分布メトリクス (L1, L2, KL, JS)
      4) バーチャート描画
    を行い、結果をファイルに出力してmetricsリストを返す。
    """
    data_counts_map = data_counts_map.to(device)
    train_data_counts_map = train_data_counts_map.to(device)
    test_data_counts_map = test_data_counts_map.to(device)

    all_betas = rbm.beta_schedule().detach().cpu().numpy()

    out_dir = os.path.dirname(output_file) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w") as f:
        f.write("=== Distribution Comparison ===\n\n")
        for r_ in round_list:
            # 実ラウンド番号 → βインデックスを取得
            bidx = dataset.round_to_idx[r_]
            f.write(f" round={r_}, beta_idx={bidx}, Beta={all_betas[bidx]:.4f}\n")

    num_local = len(round_list)
    M_all = data_counts_map.size(1)
    model_counts_map = torch.zeros(
        (num_local, M_all), dtype=torch.float32, device=device
    )
    # 各ローカルインデックスごとに未知シーケンス辞書を保持
    model_unknown_dicts: List[Dict[str, int]] = [{} for _ in range(num_local)]

    # モデルからサンプリングしてパターン頻度を集計
    for local_i, r_ in enumerate(round_list):
        # 実ラウンド番号 → βインデックス
        bidx = dataset.round_to_idx[r_]
        v_samps = sample_from_rbm(
            rbm, bidx, num_samples=samples_per_round, burn_in=50, device=device
        )
        v_np = v_samps.argmax(dim=2).cpu().numpy()  # (N, D)
        # 既知シーケンスIDと未知シーケンス文字列を分けて集計
        known_seq_ids: List[int] = []
        unknown_counts: Dict[str, int] = {}
        for i in range(v_np.shape[0]):
            seq = "".join("ACGU"[int(x)] for x in v_np[i])
            seq_id = dataset.seq_to_id.get(seq, None)
            if seq_id is not None:
                known_seq_ids.append(seq_id)
            else:
                unknown_counts[seq] = unknown_counts.get(seq, 0) + 1
        # (A) 既知シーケンスをTensorでカウント
        if known_seq_ids:
            seq_ids_tensor = torch.tensor(
                known_seq_ids, device=device, dtype=torch.long
            )
            counts = torch.bincount(seq_ids_tensor, minlength=M_all).float()
        else:
            counts = torch.zeros(M_all, device=device)
        # ローカル行に詰め替え
        model_counts_map[local_i] = counts
        model_unknown_dicts[local_i] = unknown_counts

    metrics_by_round: List[Dict[str, float]] = [None] * num_local

    with open(output_file, "a") as f:
        f.write(f"\n[Compare top {top_n} patterns]\n")
        for local_i, r_ in enumerate(round_list):
            # 実ラウンド番号 → βインデックス
            bidx = dataset.round_to_idx[r_]
            f.write(f"\n--- Round={r_} => beta_idx={bidx} ---\n")

            # 1) Data側 Top N をファイルに書き出す
            #    本来の β インデックス行を参照
            print_top_n_patterns(
                data_counts_map[bidx],
                model_counts_map[local_i],
                id_to_seq,
                top_n=top_n,
                out_file=output_file,
            )
            # 2) Model側トップ N をファイルに書き出す前にリストを作成
            # (既知シーケンスの和) + (未知シーケンスの和) を total_model とする
            total_model_known = float(model_counts_map[local_i].sum().item())
            total_model_unknown = float(sum(model_unknown_dicts[local_i].values()))
            total_model = total_model_known + total_model_unknown
            total_data = float(data_counts_map[bidx].sum().item())
            seq_to_id_map = {s: i for i, s in enumerate(id_to_seq)}

            # (A) 既知シーケンスIDを集める
            known_list: List[Tuple[str, float]] = []
            for seq_id in range(M_all):
                cnt = model_counts_map[local_i, seq_id].item()
                if cnt > 0:
                    known_list.append((id_to_seq[seq_id], cnt))

            # (B) 未知シーケンスを集計
            unknown_list: List[Tuple[str, float]] = []
            for seq_str, cnt_unknown in model_unknown_dicts[local_i].items():
                unknown_list.append((seq_str, float(cnt_unknown)))

            # (C) 統合して降順ソート
            all_model_list = known_list + unknown_list
            all_model_list.sort(key=lambda x: x[1], reverse=True)

            # 2) Model側 Top N をファイルに書き出す
            f.write(f"[Top {top_n} by Model freq]\n")
            top_model_list = all_model_list[:top_n]
            for seq_str, c_m in top_model_list:
                if seq_str in seq_to_id_map:
                    idx_known = seq_to_id_map[seq_str]
                    c_d = data_counts_map[bidx, idx_known].item()
                else:
                    c_d = 0.0
                # total_model を既知＋未知で計算済みの値に差し替え
                rate_m = (c_m / (total_model + 1e-12)) * 100.0
                rate_d = (c_d / (total_data + 1e-12)) * 100.0

                f.write(
                    f"  {seq_str}, model={c_m:.2f} ({rate_m:.2f}%), "
                    f"data={c_d:.2f} ({rate_d:.2f}%)\n"
                )

            # (A) 未知配列の合計カウント
            unknown_mass = float(sum(model_unknown_dicts[local_i].values()))

            # (B) GPU 上の Tensor として、既知ベクトルを取得
            data_vec = data_counts_map[bidx]  # Tensor, shape=(M_all,)
            model_vec = model_counts_map[local_i]  # Tensor, shape=(M_all,)

            # (C) 末尾に 1 要素だけ追加するための Tensor を用意
            zero_tensor = torch.tensor([0.0], device=device)
            unknown_mass_tensor = torch.tensor([unknown_mass], device=device)

            # (D) 拡張したベクトルを作成
            #     data_aug：最後の要素に常に 0 を割り当てる
            #     model_aug：最後の要素に "未知" の総数を割り当てる
            data_aug = torch.cat([data_vec, zero_tensor], dim=0)  # (M_all+1,)
            model_aug = torch.cat([model_vec, unknown_mass_tensor], dim=0)  # (M_all+1,)

            # (E) 拡張後のテンソル同士で距離を計算
            #     → 新しい compute_distribution_metrics を呼び出す
            dist_metrics = compute_distribution_metrics(data_aug, model_aug)

            metrics_by_round[local_i] = dist_metrics

            # (F) 計算結果をファイルに書き出し
            f.write("[Distribution metrics]\n")
            f.write(f"  L1 = {dist_metrics['L1']:.6f}\n")
            f.write(f"  L2 = {dist_metrics['L2']:.6f}\n")
            f.write(f"  KL = {dist_metrics['KL']:.6f}\n")
            f.write(f"  JS = {dist_metrics['JS']:.6f}\n")

            # 4) バーチャートを生成・保存
            nonzero_train_ids = (
                torch.nonzero(train_data_counts_map[bidx], as_tuple=True)[0]
                .cpu()
                .tolist()
            )
            nonzero_test_ids = (
                torch.nonzero(test_data_counts_map[bidx], as_tuple=True)[0]
                .cpu()
                .tolist()
            )
            train_seq_strs = {dataset.id_to_seq[i] for i in nonzero_train_ids}
            test_seq_strs = {dataset.id_to_seq[i] for i in nonzero_test_ids}

            fig_title = (
                f"Round {r_} (beta_idx={bidx}) - Top {top_n} patterns (Epoch={epoch})"
            )
            hist_png = os.path.join(
                out_dir,
                f"hist_top_{top_n}_round_{r_}_beta_{bidx}_epoch_{epoch}.png",
            )
            # Data側辞書を作成
            data_dict: Dict[str, float] = {
                dataset.id_to_seq[i]: float(data_counts_map[bidx, i].item())
                for i in range(M_all)
                if data_counts_map[bidx, i].item() > 0
            }
            # Model側辞書を作成
            model_dict: Dict[str, float] = {
                dataset.id_to_seq[i]: float(model_counts_map[local_i, i].item())
                for i in range(M_all)
                if model_counts_map[local_i, i].item() > 0
            }
            # 未知シーケンスも追記
            for seq_str, cnt_unknown in model_unknown_dicts[local_i].items():
                model_dict[seq_str] = float(cnt_unknown)

            plot_top_n_patterns_bar_chart(
                data_count=data_dict,
                model_count=model_dict,
                top_n=top_n,
                figure_title=fig_title,
                out_png_path=hist_png,
                train_seq_set=train_seq_strs,
                test_seq_set=test_seq_strs,
            )

    return metrics_by_round


def compute_timing_memory(device: torch.device) -> Tuple[float, float]:
    """
    GPUメモリ使用量をMB単位で返す。またはCPUの場合は(0.0, 0.0)。
    """
    if device.type != "cpu":
        alloc = torch.cuda.memory_allocated(device) / 1024**2
        reserved = torch.cuda.memory_reserved(device) / 1024**2
        return alloc, reserved
    else:
        return 0.0, 0.0


@torch.no_grad()
def compute_round_wise_recon_and_pl(
    rbm: BetaPottsRBM,
    onehot_tensor: torch.Tensor,
    bidx_tensor: torch.Tensor,
    device: torch.device,
    num_betas: int,
    cd_steps: int = 1,
    single_random_site: bool = True,
    batch_size: int = 1024,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    (改訂版) ラウンドごとに再構成誤差 & 疑似尤度を GPU 上でまとめて計算し、辞書で返す。
    • バッチ内ループ時に .item() や Python 側でのインデックス取得をせず、
      βごとの集計は GPU 上で完結。その後、最終的に辞書を組む段階でのみ .item() を呼び出します。
    Args:
        rbm: BetaPottsRBM または SingleBetaRBM
        onehot_tensor: (N_all, D*Q) 全データワンショットGPU Tensor
        bidx_tensor:   (N_all,) 全データのβインデックスGPU Tensor
        device: torch.device
        num_betas: βの数 K
        cd_steps: CD-k の k
        single_random_site: Trueなら1サイトPL, Falseなら全サイト平均PL
        batch_size: ミニバッチサイズ
    Returns:
        recon_dict: { β_idx: 再構成誤差, ... }
        pl_dict:    { β_idx: 疑似尤度, ... }
    """
    rbm.eval()

    N_all = onehot_tensor.size(0)
    # βごとに合計と件数を GPU 上で確保
    sum_recon = torch.zeros(num_betas, device=device)
    cnt_recon = torch.zeros(num_betas, device=device)
    sum_pl = torch.zeros(num_betas, device=device)
    cnt_pl = torch.zeros(num_betas, device=device)

    # (1) ミニバッチ単位でループし、GPU 上でまとめて計算
    for start in range(0, N_all, batch_size):
        end = min(start + batch_size, N_all)
        v_batch = onehot_tensor[start:end]  # (bsize, D*Q) on GPU
        bidx_batch = bidx_tensor[start:end]  # (bsize,)       on GPU

        # a) 再構成誤差を GPU 上で一気に算出 → (bsize,)
        per_seq_recon = reconstruction_error(
            rbm, v_batch, bidx_batch, reduction="none"
        )  # Tensor (bsize,) on GPU

        # b) 疑似尤度も同様に GPU 上で一気に算出 → (bsize,)
        per_seq_pl = compute_pseudo_likelihood_incr(
            rbm,
            v_batch,
            bidx_batch,
            single_random_site=single_random_site,
            reduction="none",
        )  # Tensor (bsize,) on GPU

        # c) バッチ中の各 β インデックスごとに “GPU 上で” 合計・カウントを更新
        unique_betas = torch.unique(bidx_batch)
        for b in unique_betas:
            # mask = (bidx_batch == b) → BoolTensor on GPU
            mask = bidx_batch == b
            # 合計再構成誤差を GPU 上で足しこむ
            sum_recon[b] += per_seq_recon[mask].sum()
            cnt_recon[b] += mask.sum()
            # 合計疑似尤度を GPU 上で足しこむ
            sum_pl[b] += per_seq_pl[mask].sum()
            cnt_pl[b] += mask.sum()

    # (2) βごとに平均を取り、Python の辞書に .item() 付きで格納
    recon_dict: Dict[int, float] = {}
    pl_dict: Dict[int, float] = {}
    for b in range(num_betas):
        if cnt_recon[b] > 0:
            recon_dict[b] = (sum_recon[b] / cnt_recon[b]).item()
        else:
            recon_dict[b] = None

        if cnt_pl[b] > 0:
            pl_dict[b] = (sum_pl[b] / cnt_pl[b]).item()
        else:
            pl_dict[b] = None

    return recon_dict, pl_dict


def plot_free_energy_histogram_singleBeta(
    train_energies: List[float],
    test_energies: List[float],
    rand_energies: List[float],
    epoch: int,
    out_dir: str,
    bins: int = 50,
):
    """
    SingleBetaRBM用: Free Energyのヒストグラム (Train / Test / Random) を描画・保存。
    Args:
        train_energies/test_energies/rand_energies: List[float]
        epoch: エポック番号
        out_dir: 出力ディレクトリ
        bins: ビン数
    """
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(8, 6))
    train_data = np.array(train_energies)
    test_data = np.array(test_energies)
    rand_data = np.array(rand_energies)
    all_data = (
        np.concatenate([train_data, test_data, rand_data])
        if (train_data.size + test_data.size + rand_data.size > 0)
        else np.array([])
    )

    if all_data.size == 0:
        plt.close()
        return

    data_min, data_max = all_data.min(), all_data.max()
    if data_min == data_max:
        data_min -= 0.5
        data_max += 0.5
    bins_array = np.linspace(data_min, data_max, bins + 1)

    if train_data.size > 0:
        w_train = np.ones(len(train_data)) * 100.0 / len(train_data)
        plt.hist(
            train_data, bins=bins_array, alpha=0.5, label="Train Data", weights=w_train
        )
    if test_data.size > 0:
        w_test = np.ones(len(test_data)) * 100.0 / len(test_data)
        plt.hist(
            test_data, bins=bins_array, alpha=0.5, label="Test Data", weights=w_test
        )
    if rand_data.size > 0:
        w_rand = np.ones(len(rand_data)) * 100.0 / len(rand_data)
        plt.hist(
            rand_data, bins=bins_array, alpha=0.5, label="Random Data", weights=w_rand
        )

    plt.xlabel("Free Energy", fontsize=10)
    plt.ylabel("Percentage (%)", fontsize=10)
    plt.title(f"SingleBetaRBM Free Energy Dist. (Epoch={epoch})", fontsize=12)
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(out_dir, f"single_rbm_free_energy_hist_epoch_{epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved singleRBM free energy histogram => {out_path}")


def plot_free_energy_histogram_by_beta(
    energies_train_by_beta: Dict[int, List[float]],
    energies_test_by_beta: Dict[int, List[float]],
    energies_rand_by_beta: Dict[int, List[float]],
    epoch: int,
    out_dir: str,
    bins: int = 50,
):
    """
    BetaPottsRBM用: 各βインデックスごとにFree Energyヒストグラムを描画・保存。
    Args:
        energies_train_by_beta/test_by_beta/rand_by_beta: {β_idx: [fe1, fe2, ...], ...}
        epoch: エポック番号
        out_dir: 出力ディレクトリ
        bins: ビン数
    """
    os.makedirs(out_dir, exist_ok=True)
    beta_indices = sorted(energies_train_by_beta.keys())
    for bidx in beta_indices:
        train_data = np.array(energies_train_by_beta.get(bidx, []))
        test_data = np.array(energies_test_by_beta.get(bidx, []))
        rand_data = np.array(energies_rand_by_beta.get(bidx, []))
        all_data = (
            np.concatenate([train_data, test_data, rand_data])
            if (train_data.size + test_data.size + rand_data.size > 0)
            else np.array([])
        )
        if all_data.size == 0:
            continue

        data_min, data_max = all_data.min(), all_data.max()
        if data_min == data_max:
            data_min -= 0.5
            data_max += 0.5
        bins_array = np.linspace(data_min, data_max, bins + 1)

        plt.figure(figsize=(8, 6))
        if train_data.size > 0:
            w_train = np.ones(len(train_data)) * 100.0 / len(train_data)
            plt.hist(
                train_data,
                bins=bins_array,
                alpha=0.5,
                label="Train Data",
                weights=w_train,
            )
        if test_data.size > 0:
            w_test = np.ones(len(test_data)) * 100.0 / len(test_data)
            plt.hist(
                test_data, bins=bins_array, alpha=0.5, label="Test Data", weights=w_test
            )
        if rand_data.size > 0:
            w_rand = np.ones(len(rand_data)) * 100.0 / len(rand_data)
            plt.hist(
                rand_data,
                bins=bins_array,
                alpha=0.5,
                label="Random Data",
                weights=w_rand,
            )

        plt.xlabel("Free Energy", fontsize=10)
        plt.ylabel("Percentage (%)", fontsize=10)
        plt.title(f"Free Energy Dist. (Beta={bidx}, Epoch={epoch})", fontsize=12)
        plt.legend()
        plt.grid(True)

        out_path = os.path.join(
            out_dir, f"free_energy_hist_beta_{bidx}_epoch_{epoch}.png"
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[INFO] Saved free energy histogram (beta={bidx}) => {out_path}")


def plot_training_history(
    epoch_list: List[int],
    train_loss_list: List[float],
    test_loss_list: List[float],
    train_recon_list: List[float],
    test_recon_list: List[float],
    train_pl_list: List[float],
    test_pl_list: List[float],
    out_path: str,
):
    """
    学習履歴: CD Loss / 再構成誤差 / 疑似尤度 を 3パネルで描画。
    Args:
        epoch_list: エポック番号リスト
        train_loss_list/test_loss_list: CD Loss
        train_recon_list/test_recon_list: 再構成誤差
        train_pl_list/test_pl_list: 疑似尤度
        out_path: 出力PNGファイルパス
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes = axes.flatten()

    # 1) CD Loss
    ax = axes[0]
    ax.plot(epoch_list, train_loss_list, marker="o", label="Train Loss")
    ax.plot(epoch_list, test_loss_list, marker="s", label="Test Loss")
    ax.set_title("CD Loss vs Epoch", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True)
    ax.legend()

    # 2) Reconstruction Error
    ax = axes[1]
    ax.plot(epoch_list, train_recon_list, marker="o", label="Train Recon")
    ax.plot(epoch_list, test_recon_list, marker="s", label="Test Recon")
    ax.set_title("Reconstruction Error vs Epoch", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error")
    ax.grid(True)
    ax.legend()

    # 3) Pseudo-likelihood
    ax = axes[2]
    ax.plot(epoch_list, train_pl_list, marker="o", label="Train -logPL")
    ax.plot(epoch_list, test_pl_list, marker="s", label="Test -logPL")
    ax.set_title("Pseudo-Likelihood vs Epoch", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("-Log PL (approx)")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved training history => {out_path}")


def plot_distribution_metrics_history(
    distribution_metrics_history: Dict[int, List[Dict[str, float]]],
    round_list: List[int],
    out_path: str,
):
    """
    学習中の distribution metrics を 2×2 プロットで可視化して保存。
    distribution_metrics_history: { epoch: [ {metric_name: value, ...}, ... ] }
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not distribution_metrics_history:
        print("[WARN] No distribution metrics data.")
        return

    epochs_sorted = sorted(distribution_metrics_history.keys())
    metric_names = ["L1", "L2", "KL", "JS"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, metric in enumerate(metric_names):
        ax = axes[idx]
        for bidx, r_ in enumerate(round_list):
            ep_list = []
            val_list = []
            for ep in epochs_sorted:
                dist_list = distribution_metrics_history[ep]  # List length = num_betas
                val = dist_list[bidx].get(metric, None)
                if val is not None:
                    ep_list.append(ep)
                    val_list.append(val)
            if ep_list:
                ax.plot(ep_list, val_list, marker="o", label=f"Round={r_}")
        ax.set_title(f"{metric} over Epoch", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved distribution metrics history => {out_path}")


def plot_beta_history(
    betas_history: List[Tuple[int, np.ndarray]],
    out_dir: str,
    current_epoch: int,
):
    """
    βの変化履歴をプロットして保存。
    Args:
        betas_history: [(epoch, np.ndarray (K,)), ...]
        out_dir: 出力ディレクトリ
        current_epoch: 現在のエポック
    """
    os.makedirs(out_dir, exist_ok=True)
    if not betas_history:
        return
    epochs = [x[0] for x in betas_history]
    betas_list = [x[1] for x in betas_history]
    betas_stacked = np.vstack(betas_list)  # (len(logged_epochs), K)
    K = betas_stacked.shape[1]

    plt.figure(figsize=(8, 6))
    for i in range(K):
        plt.plot(epochs, betas_stacked[:, i], marker="o", label=f"beta_{i}")
    plt.xlabel("Epoch")
    plt.ylabel("Beta Value")
    plt.title("Beta Schedule History", fontsize=12)
    plt.legend(loc="best")
    plt.grid(True)
    out_path = os.path.join(out_dir, f"beta_schedule_history_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved beta schedule history => {out_path}")


def plot_rbm_params_stats(
    params_history: List[Tuple[int, float, float, float, float, float, float]],
    out_dir: str,
    current_epoch: int,
):
    """
    RBMパラメータ統計 (mean absolute) をプロットして保存。
    params_history: [ (epoch, w_mean, bv_mean, bh_mean, u_mean, cv_mean, bht_mean), ... ]
    """
    os.makedirs(out_dir, exist_ok=True)
    if not params_history:
        return
    epochs = [x[0] for x in params_history]
    w_vals = [x[1] for x in params_history]
    bv_vals = [x[2] for x in params_history]
    bh_vals = [x[3] for x in params_history]
    u_vals = [x[4] for x in params_history]
    cv_vals = [x[5] for x in params_history]
    bht_vals = [x[6] for x in params_history]

    plt.figure(figsize=(10, 8))
    plt.plot(epochs, w_vals, marker="o", label="|W| mean")
    plt.plot(epochs, bv_vals, marker="s", label="|b_v| mean")
    plt.plot(epochs, bh_vals, marker="^", label="|b_h| mean")
    plt.plot(epochs, u_vals, marker="v", label="|U| mean", linestyle="--")
    plt.plot(epochs, cv_vals, marker="d", label="|c_v| mean", linestyle="-.")
    plt.plot(epochs, bht_vals, marker="x", label="|b_ht| mean", linestyle=":")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Value")
    plt.title("RBM Parameter Stats", fontsize=12)
    plt.legend(loc="best")
    plt.grid(True)
    out_path = os.path.join(out_dir, f"rbm_params_stats_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved RBM params stats => {out_path}")


def plot_round_wise_metrics_history(
    round_list: List[int],
    round_recon_history_train: Dict[int, Dict[int, float]],
    round_recon_history_test: Dict[int, Dict[int, float]],
    round_pl_history_train: Dict[int, Dict[int, float]],
    round_pl_history_test: Dict[int, Dict[int, float]],
    out_path: str,
):
    """
    ラウンドごとの Reconstruction & -Log PL を 2パネルでプロットして保存。
    history_train/test: { epoch: { round_idx: value, ... }, ... }
    Args:
        round_list: 実際のラウンド番号リスト
        round_recon_history_train/test: {epoch: {round_idx: recon, ...}, ...}
        round_pl_history_train/test: {epoch: {round_idx: pl, ...}, ...}
        out_path: 出力PNGファイルパス
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not round_recon_history_train and not round_recon_history_test:
        return

    epochs_sorted = sorted(
        set(round_recon_history_train.keys()) | set(round_recon_history_test.keys())
    )
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_left, ax_right = axes

    # Reconstruction
    for idx, r_ in enumerate(round_list):
        c = colors[idx % len(colors)]
        ep_list_tr = []
        val_list_tr = []
        ep_list_te = []
        val_list_te = []
        for ep in epochs_sorted:
            if ep in round_recon_history_train:
                # 誤：キーに r_（実ラウンド番号）を使っていた → 正しくはインデックス idx を使用
                val_tr = round_recon_history_train[ep].get(idx, None)
                if val_tr is not None:
                    ep_list_tr.append(ep)
                    val_list_tr.append(val_tr)
            if ep in round_recon_history_test:
                val_te = round_recon_history_test[ep].get(idx, None)
                if val_te is not None:
                    ep_list_te.append(ep)
                    val_list_te.append(val_te)
        if ep_list_tr:
            ax_left.plot(
                ep_list_tr,
                val_list_tr,
                color=c,
                marker="o",
                linestyle="-",
                label=f"Round={r_} Train",
            )
        if ep_list_te:
            ax_left.plot(
                ep_list_te,
                val_list_te,
                color=c,
                marker="x",
                linestyle="--",
                label=f"Round={r_} Test",
            )

    ax_left.set_title("Round-wise Reconstruction Error", fontsize=12)
    ax_left.set_xlabel("Epoch")
    ax_left.set_ylabel("Error")
    ax_left.grid(True)
    handles, labels = ax_left.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_left.legend(by_label.values(), by_label.keys())

    # -Log PL
    for idx, r_ in enumerate(round_list):
        c = colors[idx % len(colors)]
        ep_list_tr = []
        val_list_tr = []
        ep_list_te = []
        val_list_te = []
        for ep in epochs_sorted:
            if ep in round_pl_history_train:
                val_tr = round_pl_history_train[ep].get(idx, None)
                if val_tr is not None:
                    ep_list_tr.append(ep)
                    val_list_tr.append(val_tr)
            if ep in round_pl_history_test:
                val_te = round_pl_history_test[ep].get(idx, None)
                if val_te is not None:
                    ep_list_te.append(ep)
                    val_list_te.append(val_te)
        if ep_list_tr:
            ax_right.plot(
                ep_list_tr,
                val_list_tr,
                color=c,
                marker="o",
                linestyle="-",
                label=f"Round={r_} Train",
            )
        if ep_list_te:
            ax_right.plot(
                ep_list_te,
                val_list_te,
                color=c,
                marker="x",
                linestyle="--",
                label=f"Round={r_} Test",
            )

    ax_right.set_title("Round-wise -Log Pseudo-Likelihood", fontsize=12)
    ax_right.set_xlabel("Epoch")
    ax_right.set_ylabel("-Log PL")
    ax_right.grid(True)
    handles2, labels2 = ax_right.get_legend_handles_labels()
    by_label2 = dict(zip(labels2, handles2))
    ax_right.legend(by_label2.values(), by_label2.keys())

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved round-wise metrics => {out_path}")


def compute_nucleotide_marginal_weighted(
    seq_id_tensor: torch.Tensor,
    weight_tensor: torch.Tensor,
    id_to_seq: List[str],
    D: int,
) -> np.ndarray:
    """
    バッチ内のシーケンスごとの重み付き核酸マージナル分布 (位置×4) を計算。
    Args:
        seq_id_tensor: (N,) 各要素はseq_id
        weight_tensor: (N,) 各要素は重み (read_countsなど)
        id_to_seq: seq_id->seq_str
        D: シーケンス長
    Returns:
        dist: numpy array shape (D, 4), 各位置・核酸ごとの相対頻度
    """
    device = seq_id_tensor.device
    N = seq_id_tensor.size(0)

    seq_ids_np = seq_id_tensor.cpu().numpy().tolist()
    weights_np = weight_tensor.cpu().numpy().tolist()

    count_mat = np.zeros((D, 4), dtype=np.float64)
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}

    for sid, w in zip(seq_ids_np, weights_np):
        seq_str = id_to_seq[sid]
        for i, base in enumerate(seq_str):
            idx = mapping.get(base)
            if idx is not None:
                count_mat[i, idx] += w

    total_counts = count_mat.sum(axis=1, keepdims=True)
    total_counts[total_counts == 0] = 1e-12
    dist = count_mat / total_counts  # (D,4)
    return dist


def plot_marginal_distribution_comparison(
    data_dist: np.ndarray,
    model_dist: np.ndarray,
    out_path: str,
    title: str = "Nucleotide Marginal Distribution",
):
    """
    data_dist/model_dist: (D,4) numpy array
    Args:
        data_dist/model_dist: (D,4) 相対頻度 (0-1)
        out_path: 出力PNGファイルパス
        title: プロットタイトル
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    D = data_dist.shape[0]
    fig, ax = plt.subplots(figsize=(max(10, D * 0.3), 6))
    x_pos = np.arange(D)
    bar_width = 0.2
    nucleotides = ["A", "C", "G", "U"]

    for j in range(4):
        offset = (j - 1.5) * bar_width
        # Data bar
        ax.bar(
            x_pos + offset,
            data_dist[:, j] * 100.0,
            bar_width * 0.5,
            alpha=0.5,
            label=f"Data {nucleotides[j]}",
            color=f"tab:{['blue','orange','green','red'][j]}",
        )
        # Model bar
        ax.bar(
            x_pos + offset + bar_width * 0.5,
            model_dist[:, j] * 100.0,
            bar_width * 0.5,
            alpha=0.9,
            label=f"Model {nucleotides[j]}",
            color=f"tab:{['blue','orange','green','red'][j]}",
            hatch="//",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(i) for i in range(D)], rotation=90)
    ax.set_xlabel("Position", fontsize=10)
    ax.set_ylabel("Frequency (%)", fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.grid(True)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved marginal distribution plot => {out_path}")


@torch.no_grad()
def plot_marginal_distribution_comparison_by_round(
    rbm,
    dataset: RnaSeqBetaDataset,
    round_list: List[int],
    out_dir: str,
    epoch: int,
    device: torch.device,
    num_samples: int = 2000,
    burn_in: int = 50,
    file_prefix: str = "",
):
    """
    各ラウンドについて Data vs Model の1文字マージナル分布を比較して保存します。

    - 未知シーケンスもマージナル計算に含めるように変更しています。
    Args:
        rbm: BetaPottsRBM または SingleBetaRBM
        dataset: RnaSeqBetaDataset
        round_list: 実ラウンド番号のリスト（例：[1, 2, 3, ...]）
        out_dir: 出力ディレクトリ
        epoch: 今のエポック番号
        device: torch.device
        num_samples: モデルからサンプリングするサンプル数
        burn_in: バーンインステップ数
        file_prefix: ファイル名のプレフィックス
    """
    os.makedirs(out_dir, exist_ok=True)
    rbm.eval()

    # シーケンス長 D, 相の数 Q
    D = dataset.get_mode_length()
    Q = dataset.Q  # 通常は4 (A,C,G,U)
    id_to_seq = dataset.id_to_seq  # seq_id -> シーケンス文字列

    # 全データの seq_id と weight を GPU に転送しておく
    seq_id_tensor_all = dataset.seq_id_cpu.to(device)  # (N_all,)
    weight_tensor_all = dataset.weights_cpu.to(device)  # (N_all,)

    # Rounds（実ラウンド番号）→βインデックス の辞書
    round_to_idx = dataset.round_to_idx  # 例: {1:0, 2:1, 3:2, ...}
    # ここでは round_list に含まれる各 r_ についてループする
    for r_ in round_list:
        # --- (1) 実ラウンド番号 r_ を βインデックス b_idx にマップ ---
        if r_ not in round_to_idx:
            # もし意図しないラウンド番号が含まれていたらスキップ
            continue
        b_idx = round_to_idx[r_]  # 例: r_=3 -> b_idx=2

        # --- (2) データ側(実データ) のマージナル分布を計算 ---
        # dataset.bidx_cpu は各データポイントの βインデックスが (0,1,2,...) の形で入っている CPU Tensor
        mask_cpu = dataset.bidx_cpu == b_idx  # CPU 上の BoolTensor
        if mask_cpu.sum().item() == 0:
            # 当該ラウンドにデータが一件もなければスキップ
            continue

        # CPU→GPU にマスクを飛ばして使う
        mask_gpu = mask_cpu.to(device)  # GPU 上の BoolTensor
        seq_ids_b = seq_id_tensor_all[mask_gpu]  # (Nb,) そのラウンドの seq_id Tensor
        weights_b = weight_tensor_all[mask_gpu]  # (Nb,) そのラウンドの read_count 重み

        if seq_ids_b.numel() == 0:
            # 万一 負荷したら飛ばす
            continue

        # バッチ内の「位置×4」マージナル分布を計算
        data_marginal = compute_nucleotide_marginal_weighted(
            seq_ids_b, weights_b, id_to_seq, D
        )  # numpy array, shape=(D,4), 各位置・核酸の相対頻度

        # --- (3) モデルからサンプリングして、サンプル側の seq_id (既知/未知) を集める ---
        if isinstance(rbm, BetaPottsRBM):
            v_samps3d = sample_from_rbm(
                rbm,
                beta_idx=b_idx,
                num_samples=num_samples,
                burn_in=burn_in,
                device=device,
            )  # Tensor shape (num_samples, D, Q)
        else:
            # SingleBetaRBM の場合
            v_samps3d = sample_from_single_rbm(
                rbm, num_samples=num_samples, burn_in=burn_in, device=device
            )  # Tensor shape (num_samples, D, Q)

        # Tensor → numpy で「0..3 のカテゴリ」に戻す
        v_np = v_samps3d.argmax(dim=2).cpu().numpy()  # shape (num_samples, D)

        # 既知 / 未知 のシーケンス別にカウント
        # - known_seq_ids: データセットに含まれている seq_id のリスト
        # - unknown_counts: データセットに含まれないシーケンス文字列 -> 出現数
        known_seq_ids: List[int] = []
        unknown_counts: Dict[str, int] = {}

        for i in range(v_np.shape[0]):
            seq_str = "".join("ACGU"[int(x)] for x in v_np[i])
            if seq_str in dataset.seq_to_id:
                sid = dataset.seq_to_id[seq_str]
                known_seq_ids.append(sid)
            else:
                unknown_counts[seq_str] = unknown_counts.get(seq_str, 0) + 1

        # --- (4) モデル側マージナル分布を計算 (既知＋未知を含める) ---
        # (a) まず、既知シーケンス部分を処理: seq_id -> 重み(出現回数) でまとめる
        # torch.bincount を使うために tensor 化し、全ユニーク数 num_seqs 分の長さにする
        if known_seq_ids:
            known_tensor = torch.tensor(known_seq_ids, dtype=torch.long, device=device)
            # 長さ = dataset.num_seqs, 各 seq_id の出現回数
            known_counts_tensor = torch.bincount(
                known_tensor, minlength=dataset.num_seqs
            ).float()
        else:
            known_counts_tensor = torch.zeros(
                dataset.num_seqs, dtype=torch.float32, device=device
            )

        # (b) 既知の seq_id 分のマージナルを weighted で計算
        #    compute_nucleotide_marginal_weighted は (seq_id_tensor, weight_tensor) を受け取るが、
        #    ここでは「出現回数が known_counts_tensor[sid] 回」という重みを与えたいので
        #    seq_id_tensor_known = torch.arange(num_seqs)[where known_counts_tensor>0],
        #    weight_tensor_known = known_counts_tensor[where known_counts_tensor>0]
        nonzero_known_ids = (known_counts_tensor > 0).nonzero(as_tuple=False).view(-1)
        if nonzero_known_ids.numel() > 0:
            weights_known = known_counts_tensor[nonzero_known_ids]  # (K1,)
            data_for_known = compute_nucleotide_marginal_weighted(
                nonzero_known_ids,  # seq_id の tensor
                weights_known,  # 重み (float)
                id_to_seq,
                D,
            )  # numpy array (D,4)
        else:
            data_for_known = np.zeros((D, 4), dtype=np.float64)

        # (c) 未知シーケンス部分 (unknown_counts) は「文字列→出現回数」で持っているので、
        #     文字列を1つずつ展開して位置ごとに核酸を加算する
        data_for_unknown = np.zeros((D, 4), dtype=np.float64)
        if unknown_counts:
            mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
            for seq_str, cnt in unknown_counts.items():
                # seq_str の長さは D のはず（モデルが出力する seq はモード長固定）
                for pos, base in enumerate(seq_str):
                    if base in mapping:
                        data_for_unknown[pos, mapping[base]] += cnt
                    # 万一不正文字が混じっていて mapping になければ無視

        # (d) 既知と未知を足し合わせて合計マトリクスを作り → frequency に正規化
        model_count_mat = data_for_known + data_for_unknown  # shape (D,4)
        # 相対頻度に変換（各位置で合計を1にする）
        total_per_pos = model_count_mat.sum(axis=1, keepdims=True)  # shape (D,1)
        # 0除算回避
        total_per_pos[total_per_pos == 0] = 1e-12
        model_marginal = model_count_mat / total_per_pos  # numpy array (D,4)

        # --- (5) Data vs Model のマージナルをプロットして保存 ---
        out_path = os.path.join(
            out_dir, f"{file_prefix}marginal_round_{r_}_epoch_{epoch}.png"
        )
        plot_marginal_distribution_comparison(
            data_dist=data_marginal,
            model_dist=model_marginal,
            out_path=out_path,
            title=f"Nucleotide Marginal Round={r_} (Epoch={epoch})",
        )


# =====================================================================================
# 7. train/test 分割ロジック (ファイル保存/読み込み)
# =====================================================================================
def prepare_train_test_split(
    dataset: RnaSeqBetaDataset, split_file: str, test_fraction=0.1, random_seed=1234
):
    """
    - データセット内の全シーケンスを集め、train:test に分割。
    - 分割結果をJSONで保存し、再利用できるようにする。
    """
    if os.path.exists(split_file):
        print(f"[INFO] Found existing split file: {split_file}. Loading...")
        with open(split_file, "r") as f:
            split_info = json.load(f)
        train_set = set(split_info["train_seqs"])
        test_set = set(split_info["test_seqs"])
        print(
            f"[INFO] Loaded train_size={len(train_set)}, test_size={len(test_set)} from {split_file}"
        )
        return train_set, test_set

    # ファイルがない場合は新規で分割を生成
    print("[INFO] No split file found. Creating a new split...")
    random.seed(random_seed)
    all_sequences = set()
    for i in range(len(dataset)):
        _, _, _, seq_id = dataset.get_full_record(i)
        seq_str = dataset.id_to_sequence(seq_id)
        all_sequences.add(seq_str)

    all_sequences = list(all_sequences)
    random.shuffle(all_sequences)

    N_total = len(all_sequences)
    N_test = int(N_total * test_fraction)
    test_seqs = set(all_sequences[:N_test])
    train_seqs = set(all_sequences[N_test:])
    split_info = {
        "train_seqs": sorted(list(train_seqs)),
        "test_seqs": sorted(list(test_seqs)),
    }
    with open(split_file, "w") as f:
        json.dump(split_info, f, indent=2)
    print(
        f"[INFO] New split created: train_size={len(train_seqs)}, test_size={len(test_seqs)}"
    )
    print(f"[INFO] Saved to {split_file}")

    return train_seqs, test_seqs


# =====================================================================================
# 6. main: 全体の流れ
# =====================================================================================
def main(resume: bool = True):
    """
    全体の学習フローを実行するメイン関数。
    - データセット読み込み
    - train/test split
    - SingleBetaRBM 事前学習
    - BetaPottsRBM 構築＋事前学習重みコピー
    - 本学習ループ (PCD or GPUサンプリング)
    - 定期的な評価・プロット・チェックポイント
    """
    # -----------------------------
    # 1) 設定パラメータ
    # -----------------------------
    # data_dir = "./toy_data_10"
    data_dir = "./RAPT3"
    # data_dir = "./RAPT3_log"
    # data_dir = "./RAPT4"
    # data_dir = "./RAPT20"
    # data_dir = "./RAPT20_log"
    split_file = os.path.join(data_dir, "split_info.json")

    # epochs_pre_E = 100000
    epochs_pre_E = 10000
    # epochs_pre_G = 20000
    epochs_pre_G = 10000
    cd_k_pre = 2
    # cd_k_pre = 10
    # N_top_pretrain = 100000000000
    N_top_pretrain = 1000000
    # N_top_pretrain = 1000
    # N_top_pretrain = 100

    # epochs_main = 0
    epochs_main = 200000
    cd_steps_main = 2
    # cd_steps_main = 10
    use_pcd = True
    # lr_main = 1e-1
    # lr_main = 1e-2
    lr_main = 5e-3
    # lr_main = 2e-3
    # lr_main = 1e-3
    # lr_main = 5e-4  # default
    # lr_main = 2e-4
    # lr_main = 1e-4
    # lr_main = 0.0
    lr_beta = lr_main / 10.0

    # lr_preE = 1.0e-1
    # lr_preE = 1.0e-2
    # lr_preE = 5.0e-3
    # lr_preE = 2.0e-3
    lr_preE = 1.0e-3  # default
    # lr_preE = 2.0e-4
    # lr_preE = 1.0e-4
    # lr_preE = 2.0e-5
    # lr_preE = 1.0e-5
    # lr_preE = 1.0e-6
    # lr_preG = 1.0e-3
    lr_preG = 1.0e-4  # default
    # lr_preG = 2.0e-5
    # lr_preG = 1.0e-5

    # reg_lambda = 1e-6
    # reg_lambda = 1e-5
    reg_lambda = 1e-4  # lr_main = 5e-4
    # reg_lambda = 1e-3  # lr_main = 2e-4 ??
    # reg_lambda = 1e-2
    beta_reg_lambda = 1e-6
    batch_size = 1024 * 64
    # batch_size = 1024

    light_log_interval = 1000
    heavy_log_interval = 10000

    light_interval_preE = light_log_interval
    heavy_interval_preE = heavy_log_interval
    light_interval_preG = light_log_interval  # Pre-G の軽量出力間隔
    heavy_interval_preG = heavy_log_interval

    light_interval_main = light_log_interval  # Main の軽量出力間隔
    heavy_interval_main = heavy_log_interval

    samples_per_round_main = 10000
    samples_for_distribution_main = 10000
    samples_for_pretrain = 10000

    pct_start = 0.1
    div_factor = 20.0
    final_div_factor = 1e2
    three_phase = True

    # # ReduceLROnPlateauの設定
    # patience_reduce = 500
    # factor_reduce = 0.5
    # min_lr = 1e-6
    # threshold_reduce = 1e-5

    pretrain_E = True
    pretrain_G = True

    # pretrain_E = True
    # pretrain_G = False

    # --- 追加：E系とG系それぞれの隠れユニット数
    # hidden_units_factor_E = 32  # E 用
    hidden_units_factor_E = 8  # E 用
    # hidden_units_factor_E = 4  # E 用
    hidden_units_factor_G = 4  # G 用

    device_str = pick_free_gpu()
    device = torch.device(device_str)
    print(f"[INFO] device={device}")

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
    train_seqs, test_seqs = prepare_train_test_split(
        dataset=dataset, split_file=split_file, test_fraction=0.1, random_seed=1234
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

    ds_train = SeqSubset(dataset, train_indices)
    ds_test = SeqSubset(dataset, test_indices)

    train_seq_ids = [dataset.get_full_record(i)[3] for i in train_indices]
    test_seq_ids = [dataset.get_full_record(i)[3] for i in test_indices]
    train_weights = torch.tensor(
        [dataset.get_full_record(i)[2] for i in train_indices], device=device
    )
    test_weights = torch.tensor(
        [dataset.get_full_record(i)[2] for i in test_indices], device=device
    )

    use_gpu_sampling = True  # GPUサンプリングをデフォルトとする

    if not use_gpu_sampling:
        # CPUサンプリング: WeightedRandomSampler + DataLoader
        sample_count_train = (len(train_indices) // batch_size + 1) * batch_size
        sample_count_test = (len(test_indices) // batch_size + 1) * batch_size

        sampler_train = WeightedRandomSampler(
            weights=[dataset.get_full_record(i)[2] for i in train_indices],
            num_samples=sample_count_train,
            replacement=True,
        )
        sampler_test = WeightedRandomSampler(
            weights=[dataset.get_full_record(i)[2] for i in test_indices],
            num_samples=sample_count_test,
            replacement=True,
        )

        train_loader = DataLoader(
            ds_train,
            batch_size=batch_size,
            sampler=sampler_train,
            drop_last=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        test_loader = DataLoader(
            ds_test,
            batch_size=batch_size,
            sampler=sampler_test,
            drop_last=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )

        # GPUサンプリング用の全Tensorは使わない
        all_onehot = None
        all_bidx = None
        all_seq_id = None
        all_weights = None
        train_onehot_tensor = None
        train_bidx_tensor = None
        test_onehot_tensor = None
        test_bidx_tensor = None

    else:
        # GPUサンプリング: onehot, bidx, seq_idをGPUへ転送
        all_onehot, all_bidx, all_seq_id = dataset.to_gpu_tensors(device)
        all_weights = dataset.weights_cpu.to(device)

        N_all = all_onehot.size(0)
        train_idx_tensor = torch.tensor(train_indices, dtype=torch.long, device=device)
        test_idx_tensor = torch.tensor(test_indices, dtype=torch.long, device=device)

        # train/test Tensorも作成
        train_onehot_tensor = all_onehot[train_idx_tensor]
        train_bidx_tensor = all_bidx[train_idx_tensor]
        test_onehot_tensor = all_onehot[test_idx_tensor]
        test_bidx_tensor = all_bidx[test_idx_tensor]

        train_loader = None
        test_loader = None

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

    # --- (A) train最終ラウンド上位 N_top_pretrain を取得 (E用)
    final_train_records: List[Tuple[int, float]] = []
    for i in range(len(dataset)):
        _, b_, rc, seq_id = dataset.get_full_record(i)
        if b_ == idx_final and dataset.id_to_seq[seq_id] in train_seqs:
            final_train_records.append((seq_id, rc))
    final_train_records.sort(key=lambda x: x[1], reverse=True)
    N_top_E = min(len(final_train_records), N_top_pretrain)
    final_top_train_ids = [sid for sid, _ in final_train_records[:N_top_E]]
    final_top_indices_train = [
        i
        for i in train_indices
        if (
            dataset.get_full_record(i)[1] == idx_final
            and dataset.get_full_record(i)[3] in final_top_train_ids
        )
    ]

    ds_final_top_train_E = Subset(dataset, final_top_indices_train)
    weights_final_top_train_E = [
        dataset.get_full_record(i)[2] for i in final_top_indices_train
    ]
    sampler_final_top_train_E = WeightedRandomSampler(
        weights_final_top_train_E,
        num_samples=len(weights_final_top_train_E) * 5,
        replacement=True,
    )
    loader_final_top_train_E = DataLoader(
        ds_final_top_train_E,
        batch_size=batch_size,
        sampler=sampler_final_top_train_E,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # --- (B) test最終ラウンド上位 N_top_pretrain を取得 (E用)
    final_test_records: List[Tuple[int, float]] = []
    for i in range(len(dataset)):
        _, b_, rc, seq_id = dataset.get_full_record(i)
        if b_ == idx_final and dataset.id_to_seq[seq_id] in test_seqs:
            final_test_records.append((seq_id, rc))
    final_test_records.sort(key=lambda x: x[1], reverse=True)
    N_top_test_E = min(len(final_test_records), N_top_pretrain)

    final_top_indices_test = [
        i
        for i in test_indices
        if (
            dataset.get_full_record(i)[1] == idx_final
            and dataset.get_full_record(i)[3]
            in {sid for sid, _ in final_test_records[:N_top_test_E]}
        )
    ]

    ds_final_top_test_E = Subset(dataset, final_top_indices_test)
    weights_final_top_test_E = [
        dataset.get_full_record(i)[2] for i in final_top_indices_test
    ]
    sampler_final_top_test_E = WeightedRandomSampler(
        weights_final_top_test_E,
        num_samples=len(weights_final_top_test_E) * 5,
        replacement=True,
    )
    loader_final_top_test_E = DataLoader(
        ds_final_top_test_E,
        batch_size=batch_size,
        sampler=sampler_final_top_test_E,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # --- (C) train最初のラウンド上位 N_top_pretrain を取得 (G用)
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

    ds_first_top_train_G = Subset(dataset, first_top_indices_train)
    weights_first_top_train_G = [
        dataset.get_full_record(i)[2] for i in first_top_indices_train
    ]
    sampler_first_top_train_G = WeightedRandomSampler(
        weights_first_top_train_G,
        num_samples=len(weights_first_top_train_G) * 5,
        replacement=True,
    )
    loader_first_top_train_G = DataLoader(
        ds_first_top_train_G,
        batch_size=batch_size,
        sampler=sampler_first_top_train_G,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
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

    ds_first_top_test_G = Subset(dataset, first_top_indices_test)
    weights_first_top_test_G = [
        dataset.get_full_record(i)[2] for i in first_top_indices_test
    ]
    sampler_first_top_test_G = WeightedRandomSampler(
        weights_first_top_test_G,
        num_samples=len(weights_first_top_test_G) * 5,
        replacement=True,
    )
    loader_first_top_test_G = DataLoader(
        ds_first_top_test_G,
        batch_size=batch_size,
        sampler=sampler_first_top_test_G,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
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
        os.makedirs(out_dir, exist_ok=True)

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
            out_dir=out_dir,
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
        out_txt = os.path.join(
            out_dir, f"single_distribution_comparison_{suffix}_epoch_{epoch}.txt"
        )

        # 4) 呼び出し
        metrics = print_distribution_comparison_singleBeta(
            rbm=rbm,
            round_list=rounds,
            data_counts_map=data_dicts,
            train_data_counts_map=train_dicts,
            test_data_counts_map=test_dicts,
            output_file=out_txt,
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
        f"lrMain{lr_main}_lrBeta{lr_beta}_lrE{lr_preE}_lrG{lr_preG}"
        f"reg{reg_lambda}_betaReg{beta_reg_lambda}"
        f"_useE{pretrain_E}_useG{pretrain_G}_Npre{N_top_pretrain}"
        f"_epE{epochs_pre_E}_epG_{epochs_pre_G}_epMain{epochs_main}_cdPre{cd_k_pre}_usePCD{use_pcd}"
        f"_hE{hidden_units_factor_E}_hG{hidden_units_factor_G}_batch{batch_size}"
        f"_pctStart{pct_start}_divFactor{div_factor}_finalDiv{final_div_factor}_threePhase{three_phase}"
        # f"factorReduce{factor_reduce}_patienceReduce{patience_reduce}_minLR{min_lr}_thresholdReduce{threshold_reduce}"
    )
    output_dir = os.path.join(data_dir, f"Result_{param_str}")
    os.makedirs(output_dir, exist_ok=True)

    # -----------------------------
    # 5) SingleBetaRBM 事前学習
    # -----------------------------
    if pretrain_G:
        single_rbm_G = SingleBetaRBM(
            D, Q, D * hidden_units_factor_G, reg_lambda=reg_lambda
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

    if pretrain_G:
        print("\n=== [Pre-training SingleBetaRBM for G (First Round)] ===")
        pretrainG_dir = os.path.join(
            output_dir,
            f"pretrainG",
        )
        os.makedirs(pretrainG_dir, exist_ok=True)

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

                ep_list_preG.append(ep)
                tr_loss_list_preG.append(tr_loss)
                te_loss_list_preG.append(te_loss)
                tr_recon_list_preG.append(tr_recon)
                te_recon_list_preG.append(te_recon)
                tr_pl_list_preG.append(tr_pl)
                te_pl_list_preG.append(te_pl)
                pretrain_history_path_G = os.path.join(
                    pretrainG_dir, f"pretrainG_history_epoch_{ep}.png"
                )
                plot_training_history(
                    epoch_list=ep_list_preG,
                    train_loss_list=tr_loss_list_preG,
                    test_loss_list=te_loss_list_preG,
                    train_recon_list=tr_recon_list_preG,
                    test_recon_list=te_recon_list_preG,
                    train_pl_list=tr_pl_list_preG,
                    test_pl_list=te_pl_list_preG,
                    out_path=pretrain_history_path_G,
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
                    out_path=os.path.join(
                        pretrainG_dir, f"dist_metrics_history_G_epoch_{ep}.png"
                    ),
                )

            else:
                print(
                    f"[Pretrain-G Ep={ep}/{epochs_pre_G}] lossTrain={avg_loss_train:.4f}"
                )

        # G用モデル保存
        pretrainG_path = os.path.join(pretrainG_dir, "pretrained_single_rbm_G.pth")
        torch.save({"model_state_dict": single_rbm_G.state_dict()}, pretrainG_path)
        print(f"[INFO] saved single_rbm_G => {pretrainG_path}")

    if pretrain_E:
        print("\n=== [Pre-training E in BetaPottsRBM with frozen G (Final Round)] ===")

        pretrainE_dir = os.path.join(output_dir, f"pretrainE")
        os.makedirs(pretrainE_dir, exist_ok=True)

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
            hidden_units=D * hidden_units_factor_E,
            num_betas=num_betas,
            hidden_units_g=D * hidden_units_factor_G,
            reg_lambda=reg_lambda,
            beta_reg_lambda=0.0,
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
                plot_training_history(
                    epoch_list=ep_list_preE,
                    train_loss_list=tr_loss_list_preE,
                    test_loss_list=te_loss_list_preE,
                    train_recon_list=tr_recon_list_preE,
                    test_recon_list=te_recon_list_preE,
                    train_pl_list=tr_pl_list_preE,
                    test_pl_list=te_pl_list_preE,
                    out_path=os.path.join(
                        pretrainE_dir, f"pretrainE_history_epoch_{ep}.png"
                    ),
                )
            # heavy_interval_preE: 分布比較, 自由エネルギーヒストグラム, メトリクス履歴
            if (ep % heavy_interval_preE == 0) or (ep == epochs_pre_E - 1):
                # 分布比較 (最終ラウンドのみ)
                dist_metrics = print_distribution_comparison(
                    rbm=pretrain_model_E,
                    data_counts_map=data_counts_map_all,
                    round_list=[r_final],
                    output_file=os.path.join(
                        pretrainE_dir, f"dist_comp_E_epoch_{ep}.txt"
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
                    bidx=idx_final,
                    device=device,
                )
                fe_rand_dict = {idx_final: fe_rand}
                plot_free_energy_histogram_by_beta(
                    energies_train_by_beta=fe_train,
                    energies_test_by_beta=fe_test,
                    energies_rand_by_beta={idx_final: fe_rand},
                    epoch=ep,
                    out_dir=pretrainE_dir,
                    bins=50,
                )
                # メトリクス履歴プロット
                plot_distribution_metrics_history(
                    distribution_metrics_history=dist_metrics_history_E,
                    round_list=[r_final],
                    out_path=os.path.join(
                        pretrainE_dir, f"dist_metrics_history_E_epoch_{ep}.png"
                    ),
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
        pretrainE_path = os.path.join(pretrainE_dir, "pretrained_E_in_BetaPottsRBM.pth")
        torch.save({"model_state_dict": pretrain_model_E.state_dict()}, pretrainE_path)
        print(f"[INFO] saved E-in-BetaPottsRBM => {pretrainE_path}")
    # -----------------------------
    # 6) BetaPottsRBM 構築 + 事前学習重みの読み込み (EとG)
    # -----------------------------
    if epochs_main <= 0:
        print("[INFO] No main training epochs specified, exiting.")
        return

    rbm = BetaPottsRBM(
        D=D,
        Q=Q,
        hidden_units=D * hidden_units_factor_E,  # E 用ユニット数
        num_betas=num_betas,
        hidden_units_g=D * hidden_units_factor_G,  # G 用ユニット数
        reg_lambda=reg_lambda,
        beta_reg_lambda=beta_reg_lambda,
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
        ckpt_pattern = os.path.join(output_dir, "checkpoint_epoch_*.pth")
        ckpt_files = glob.glob(ckpt_pattern)
        if ckpt_files:
            epochs_found = []
            for cf in ckpt_files:
                m_ = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(cf))
                if m_:
                    ep_num = int(m_.group(1))
                    epochs_found.append((ep_num, cf))
            if epochs_found:
                epochs_found.sort(key=lambda x: x[0])
                latest_epoch, latest_file = epochs_found[-1]
                checkpoint_resume = torch.load(latest_file, map_location=device)
                rbm.load_state_dict(checkpoint_resume["model_state_dict"])
                optimizer.load_state_dict(checkpoint_resume["optimizer_state_dict"])
                start_epoch = checkpoint_resume["epoch"] + 1
                print(f"[INFO] Resumed from {latest_file} (epoch={latest_epoch})")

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
                    total_batch_loss = total_batch_loss / float(B_)
                    total_batch_loss.backward()
                    optimizer.step()
                    scheduler.step()
                    sum_loss_ep += total_batch_loss.item() * B_
                else:
                    vneg = v_batch.clone()
                    for _ in range(cd_steps_main):
                        vneg, _ = rbm(vneg, bidx_batch)
                    loss_val, _, _ = compute_loss(
                        rbm, v_batch, bidx_batch, vneg, bidx_batch
                    )
                    loss_val.backward()
                    optimizer.step()
                    scheduler.step()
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
                    total_batch_loss = total_batch_loss / float(batch_size)
                    total_batch_loss.backward()

                    debug_dir = os.path.join(output_dir, "debug_initial")
                    if ep == start_epoch and step_idx == 0:
                        print("[DEBUG]  optimizer.step() 前の分布を計算中 …")
                        os.makedirs(debug_dir, exist_ok=True)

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
                            out_dir=debug_dir,
                        )

                        plot_marginal_distribution_comparison_by_round(
                            rbm=rbm,
                            dataset=dataset,
                            round_list=round_list,
                            out_dir=debug_dir,
                            epoch=ep,
                            device=device,
                            num_samples=samples_per_round_main,
                            burn_in=50,
                            file_prefix="main_rbm_",
                        )
                        dist_comp_file = os.path.join(
                            debug_dir, f"distribution_comparison_epoch_{ep}.txt"
                        )
                        metrics_by_round = print_distribution_comparison(
                            rbm=rbm,
                            data_counts_map=data_counts_map_all,
                            round_list=round_list,
                            output_file=dist_comp_file,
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
                    # scheduler.step(metrics=total_batch_loss)
                    sum_loss_ep += total_batch_loss.item() * batch_size
                else:
                    vneg = v_batch.clone()
                    for _ in range(cd_steps_main):
                        vneg, _ = rbm(vneg, bidx_batch)
                    loss_val, _, _ = compute_loss(
                        rbm, v_batch, bidx_batch, vneg, bidx_batch
                    )
                    loss_val.backward()
                    optimizer.step()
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

            avg_test_loss = sum_test_loss_ / max(sum_test_count_, 1e-12)

            train_loss_list.append(sum_loss_ep / max(count_train_ep, 1e-12))
            test_loss_list.append(avg_test_loss)

            train_recon_list.append(avg_recon_train)
            test_recon_list.append(avg_recon_test)

            train_pl_list.append(overall_pl_train)
            test_pl_list.append(overall_pl_test)

            epoch_list_for_plot.append(ep)
            ckpt_path = os.path.join(output_dir, f"checkpoint_epoch_{ep}.pth")
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": rbm.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                ckpt_path,
            )
            training_curves_path = os.path.join(
                output_dir, f"training_curves_epoch_{ep}.png"
            )
            plot_training_history(
                epoch_list=epoch_list_for_plot,
                train_loss_list=train_loss_list,
                test_loss_list=test_loss_list,
                train_recon_list=train_recon_list,
                test_recon_list=test_recon_list,
                train_pl_list=train_pl_list,
                test_pl_list=test_pl_list,
                out_path=training_curves_path,
            )
            cur_betas = rbm.beta_schedule().detach().cpu().numpy()
            betas_history.append((ep, cur_betas))
            plot_beta_history(betas_history, output_dir, ep)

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
            plot_rbm_params_stats(params_history, output_dir, ep)

            # 11) ラウンドごとの履歴プロット
            round_metrics_fig = os.path.join(
                output_dir, f"round_wise_metrics_history_epoch_{ep}.png"
            )
            plot_round_wise_metrics_history(
                round_list,
                round_recon_history_train,
                round_recon_history_test,
                round_pl_history_train,
                round_pl_history_test,
                round_metrics_fig,
            )

            # training history / params stats / beta schedule history はここで継続
        else:
            avg_train_loss = sum_loss_ep / max(count_train_ep, 1e-12)
            print(
                f"(epoch={ep}) train_loss={avg_train_loss:.4f} [no test evaluation now]"
            )

        # --- 重量出力: distribution 比較・Free-Energy ヒストグラム・TopN・マージナルなど ---
        if (ep % heavy_interval_main == 0) or (ep == epochs_main - 1):
            print(f"[INFO] Start heavy eval at Epoch {ep}")

            # 5) 分布比較・メトリクス保存
            dist_comp_file = os.path.join(
                output_dir, f"distribution_comparison_epoch_{ep}.txt"
            )
            metrics_by_round = print_distribution_comparison(
                rbm=rbm,
                data_counts_map=data_counts_map_all,
                round_list=round_list,
                output_file=dist_comp_file,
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
                out_dir=output_dir,
            )

            # 7) Marginal Comparison by Round
            plot_marginal_distribution_comparison_by_round(
                rbm=rbm,
                dataset=dataset,
                round_list=round_list,
                out_dir=output_dir,
                epoch=ep,
                device=device,
                num_samples=samples_per_round_main,
                burn_in=50,
                file_prefix="main_rbm_",
            )
            distribution_metrics_history[ep] = metrics_by_round
            dist_metrics_fig = os.path.join(
                output_dir, f"distribution_metrics_history_epoch_{ep}.png"
            )
            plot_distribution_metrics_history(
                distribution_metrics_history, round_list, dist_metrics_fig
            )

        # 評価フェーズ

    # 最終的なβ値を表示
    final_betas = rbm.beta_schedule().detach().cpu().numpy()
    print("\n=== Learned Beta values ===")
    for i, r_ in enumerate(round_list):
        print(f"  round={r_} -> beta_idx={i}, Beta={final_betas[i]:.4f}")

    print("[Done]")


# =====================================================================================
# 8. メイン実行
# =====================================================================================
if __name__ == "__main__":
    main(resume=False)
