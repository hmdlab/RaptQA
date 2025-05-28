# selex_rbm_core.py
import glob
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import matplotlib

matplotlib.use("Agg")  # 画像ファイル保存のため
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


# =====================================================================================
# 1. pick_free_gpu(): GPU選択
# =====================================================================================
def pick_free_gpu() -> str:
    """
    システム内で利用可能なGPUのうち、最も空きメモリが大きいものを選択する。
    なければCPUを返す。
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
# 2. Dataset: RnaSeqBetaDataset
# =====================================================================================
class RnaSeqBetaDataset(Dataset):
    """
    SELEXの複数ラウンドCSVから (one-hotベクトル, round_idx) を取り出すDataset。
    read_countsは重み付けに使えるように self.weights に格納。

    ここでは「モード長のみ」を残して、それ以外の長さのシーケンスは破棄している点に注意。
    """

    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir

        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        if len(csv_files) == 0:
            raise FileNotFoundError(f"No CSV files in '{data_dir}'")

        round_data_map = defaultdict(list)
        length_counter = Counter()

        for csv_path in csv_files:
            fname = os.path.basename(csv_path)
            round_num = self._extract_round(fname)
            if round_num is None:
                continue
            df = pd.read_csv(csv_path)
            if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
                raise ValueError(f"CSV {fname} missing required columns.")

            for _, row in df.iterrows():
                seq_ = str(row["Aptamer_sequence"]).upper().strip()
                seq_ = seq_.replace("T", "U")

                rc_ = float(row["read_counts"])
                round_data_map[round_num].append((seq_, rc_))
                length_counter[len(seq_)] += rc_

        if len(round_data_map) == 0:
            raise ValueError("No valid data found.")

        # 最頻長 (mode length) を求める
        self.mode_length = length_counter.most_common(1)[0][0]
        print(f"[INFO] mode_length = {self.mode_length}")

        self.rounds_sorted = sorted(round_data_map.keys())
        self.round_to_idx = {r: i for i, r in enumerate(self.rounds_sorted)}
        self.num_betas = len(self.rounds_sorted)
        print(f"[INFO] Rounds => {self.rounds_sorted} (num_betas={self.num_betas})")

        data_list = []
        for rnum in self.rounds_sorted:
            bidx = self.round_to_idx[rnum]
            for seq, rc in round_data_map[rnum]:
                if len(seq) == self.mode_length:
                    oh = rna_seq_to_onehot(seq)
                    data_list.append((oh, bidx, rc, seq))

        self.data_list = data_list
        self.weights = [float(item[2]) for item in data_list]
        self._length = len(data_list)
        print(f"[INFO] Final usable data size = {self._length}")

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        oh, bidx, rc, seq_str = self.data_list[idx]
        return oh, bidx

    def get_weights(self) -> List[float]:
        return self.weights

    def get_num_betas(self) -> int:
        return self.num_betas

    def get_mode_length(self) -> int:
        return self.mode_length

    def get_rounds_sorted(self) -> List[int]:
        return self.rounds_sorted

    def get_full_record(self, idx):
        return self.data_list[idx]

    @staticmethod
    def _extract_round(fname: str) -> int:
        m = re.search(r"(\d+)R", fname)
        if m:
            return int(m.group(1))
        return None


class SeqSubset(torch.utils.data.Subset):
    def __getattr__(self, item):
        return getattr(self.dataset, item)


# =====================================================================================
# 3. One-Hot変換ユーティリティ
# =====================================================================================
def rna_seq_to_onehot(seq: str) -> torch.Tensor:
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    length = len(seq)
    out = torch.zeros(length * 4, dtype=torch.float32)
    for i, base in enumerate(seq):
        if base in mapping:
            idx = mapping[base]
            out[i * 4 + idx] = 1.0
    return out


def onehot_to_rna_seq(v: torch.Tensor) -> str:
    mapping = ["A", "C", "G", "U"]
    L4 = v.size(0)
    if L4 % 4 != 0:
        raise ValueError("Dimension not multiple of 4.")
    D = L4 // 4
    v_2d = v.view(D, 4)
    cat_ids = v_2d.argmax(dim=1).tolist()
    seq = "".join(mapping[c] for c in cat_ids)
    return seq


# =====================================================================================
# 4. SingleBetaRBM (事前学習用)
# =====================================================================================
class SingleBetaRBM(nn.Module):
    """
    通常のPotts型RBM (β=1固定と想定)。
    """

    def __init__(self, D: int, Q: int, hidden_units: int, reg_lambda=0.0):
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.reg_lambda = reg_lambda

        scale = 0.1
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(torch.zeros(hidden_units))

    def sample_h(self, v: torch.Tensor):
        B = v.size(0)
        W_2d = self.W.view(self.D * self.Q, self.hidden_units)
        v_2d = v.view(B, self.D * self.Q)

        linear_h = torch.matmul(v_2d, W_2d) + self.b_h
        p_h = torch.sigmoid(linear_h)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor):
        B = h.size(0)
        W_2d_T = self.W.permute(2, 0, 1).reshape(self.hidden_units, self.D * self.Q)

        linear_v = torch.matmul(h, W_2d_T) + self.b_v.view(-1)
        linear_v_3d = linear_v.view(B, self.D, self.Q)
        probs_2d = F.softmax(linear_v_3d.view(B * self.D, self.Q), dim=1)
        cat_ids_2d = torch.multinomial(probs_2d, 1)
        oh_2d = torch.zeros_like(probs_2d).scatter_(1, cat_ids_2d, 1.0)
        v_out_3d = oh_2d.view(B, self.D, self.Q)
        return v_out_3d.view(B, -1), probs_2d.view(B, -1)

    def forward(self, v: torch.Tensor):
        h, _ = self.sample_h(v)
        v_recon, p_v = self.sample_v(h)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)
        vbias_term = (v_3d * self.b_v).sum(dim=(1, 2))

        linear_h = (
            torch.matmul(
                v.view(B, self.D * self.Q),
                self.W.view(self.D * self.Q, self.hidden_units),
            )
            + self.b_h
        )
        hidden_term = F.softplus(linear_h).sum(dim=1)

        return -(vbias_term + hidden_term)

    def l2_1_regularization(self):
        if self.reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        reg_val = 0.0
        for j in range(self.hidden_units):
            group_l1 = self.W[:, :, j].abs().sum()
            reg_val += group_l1**2
        return 0.5 * self.reg_lambda * reg_val

    def regularization_loss(self):
        return self.l2_1_regularization()


def single_beta_cd_loss(rbm: SingleBetaRBM, v0: torch.Tensor, cd_k=1):
    """
    CD-k: F(v0) - F(vk) + 正則化
    """
    F0 = rbm.free_energy(v0).mean()
    vk = v0.clone()
    for _ in range(cd_k):
        vk, _ = rbm(vk)
    Fk = rbm.free_energy(vk).mean()
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    return cd_val + reg_val


# =====================================================================================
# 5. BetaSchedule & BetaPottsRBM (複数β)
# =====================================================================================
class BetaSchedule(nn.Module):
    """
    num_betas = K の場合に、最初をβ_0とし、差分パラメータdiff_paramsを
    softplusで正に制限して積み上げる。
    """

    def __init__(self, K: int):
        super().__init__()
        self.K = K
        if K > 1:
            self.diff_params = nn.Parameter(torch.zeros(K - 1))
        else:
            # self.diff_params = None
            self.register_buffer("beta_min", torch.tensor([0.1]))

    def forward(self) -> torch.Tensor:
        if self.K == 1:
            return self.beta_min

        diffs = F.softplus(self.diff_params)
        betas = [torch.tensor(0.1, device=diffs.device)]
        for i in range(self.K - 1):
            betas.append(betas[-1] + diffs[i])
        return torch.stack(betas)


class BetaPottsRBM(nn.Module):
    """
    ラウンド毎に別の逆温度βを学習するPotts RBM。
    """

    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units: int,
        num_betas: int,
        reg_lambda=0.0,
        beta_reg_lambda=0.0,
        beta_dist_reg_lambda=0.0,
    ):
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.reg_lambda = reg_lambda
        self.beta_reg_lambda = beta_reg_lambda
        self.beta_dist_reg_lambda = beta_dist_reg_lambda

        scale = 0.1
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(torch.zeros(hidden_units))

        self.beta_schedule = BetaSchedule(num_betas)

    def sample_h(self, v: torch.Tensor, beta_idx: torch.Tensor):
        B = v.size(0)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]

        v_2d = v.view(B, self.D * self.Q)
        W_2d = self.W.view(self.D * self.Q, self.hidden_units)

        linear_2d = torch.matmul(v_2d, W_2d) + self.b_h
        linear_2d = linear_2d * betas_for_batch.unsqueeze(1)

        p_h = torch.sigmoid(linear_2d)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor, beta_idx: torch.Tensor):
        B = h.size(0)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]

        W_2d_T = self.W.permute(2, 0, 1).reshape(self.hidden_units, self.D * self.Q)
        linear_v_2d = torch.matmul(h, W_2d_T) + self.b_v.view(-1)
        linear_v_2d = linear_v_2d * betas_for_batch.unsqueeze(1)

        linear_v_3d = linear_v_2d.view(B, self.D, self.Q)
        probs_2d = F.softmax(linear_v_3d.view(B * self.D, self.Q), dim=1)
        cat_ids_2d = torch.multinomial(probs_2d, 1)
        oh_2d = torch.zeros_like(probs_2d).scatter_(1, cat_ids_2d, 1.0)
        v_out_3d = oh_2d.view(B, self.D, self.Q)
        return v_out_3d.view(B, -1), probs_2d.view(B, -1)

    def forward(self, v: torch.Tensor, beta_idx: torch.Tensor):
        """
        1 step of CD (v->h->v_recon) をforwardで返す。
        """
        h, _ = self.sample_h(v, beta_idx)
        v_recon, p_v = self.sample_v(h, beta_idx)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        B = v.size(0)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]

        v_3d = v.view(B, self.D, self.Q)
        vbias_term = (v_3d * self.b_v).sum(dim=(1, 2))

        v_2d = v.view(B, self.D * self.Q)
        W_2d = self.W.view(self.D * self.Q, self.hidden_units)
        linear_2d = torch.matmul(v_2d, W_2d) + self.b_h
        linear_2d = linear_2d * betas_for_batch.unsqueeze(1)
        hidden_term = F.softplus(linear_2d).sum(dim=1)

        free_en = -(betas_for_batch * vbias_term + hidden_term)
        return free_en

    def free_energy_mean(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        return self.free_energy(v, beta_idx).mean()

    # ---------------- Regularization ----------------
    def l2_1_regularization(self) -> torch.Tensor:
        if self.reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        reg_val = 0.0
        for j in range(self.hidden_units):
            group_l1 = self.W[:, :, j].abs().sum()
            reg_val += group_l1**2
        return 0.5 * self.reg_lambda * reg_val

    def beta_all_regularization(self) -> torch.Tensor:
        if self.beta_reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        all_betas = self.beta_schedule()
        diff = all_betas - all_betas[0]
        return self.beta_reg_lambda * (diff**2).sum()

    def regularization_loss(self) -> torch.Tensor:
        reg_val = self.l2_1_regularization()
        reg_val += self.beta_all_regularization()
        return reg_val


def compute_loss(
    rbm: BetaPottsRBM,
    v0: torch.Tensor,
    bidx0: torch.Tensor,
    vk: torch.Tensor,
    bidxk: torch.Tensor,
):
    """
    F(v0) - F(vk) + 正則化
    """
    F0 = rbm.free_energy_mean(v0, bidx0)
    Fk = rbm.free_energy_mean(vk, bidxk)
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    return cd_val + reg_val, F0.detach(), Fk.detach()


# =====================================================================================
# 6. 再構成誤差・疑似尤度・分布比較・可視化など
# =====================================================================================
#
# def reconstruction_error(rbm: BetaPottsRBM, v_batch: torch.Tensor, bidx_batch: torch.Tensor):
#     rbm.eval()
#     with torch.no_grad():
#         h, _ = rbm.sample_h(v_batch, bidx_batch)
#         v_recon, _ = rbm.sample_v(h, bidx_batch)
#         B = v_batch.size(0)
#         D = rbm.D
#         Q = rbm.Q
#         orig_cat = v_batch.view(B, D, Q).argmax(dim=2)
#         recon_cat = v_recon.view(B, D, Q).argmax(dim=2)
#         mismatches = (orig_cat != recon_cat).sum().item()
#         mismatch_fraction = mismatches / (B * D)
#     return mismatch_fraction
#
#
# def reconstruction_error_single(rbm: SingleBetaRBM, v_batch: torch.Tensor):
#     """
#     SingleBetaRBM用のrecon error
#     """
#     rbm.eval()
#     with torch.no_grad():
#         h, _ = rbm.sample_h(v_batch)
#         v_recon, _ = rbm.sample_v(h)
#         B, DQ = v_batch.shape
#         D = rbm.D
#         Q = rbm.Q
#         orig_cat = v_batch.view(B, D, Q).argmax(dim=2)
#         recon_cat = v_recon.view(B, D, Q).argmax(dim=2)
#         mismatches = (orig_cat != recon_cat).sum().item()
#         mismatch_fraction = mismatches / (B * D)
#     return mismatch_fraction
#
def reconstruction_error(
    rbm: BetaPottsRBM,
    v_batch: torch.Tensor,
    bidx_batch: torch.Tensor,
    reduction: str = "mean",  # ★ 追加
) -> torch.Tensor | float:
    """
    PottsRBM の再構成誤差（カテゴリ不一致率）
    reduction : "mean" | "sum" | "none"
    """
    rbm.eval()
    B, D, Q = v_batch.size(0), rbm.D, rbm.Q
    device = v_batch.device

    with torch.no_grad():
        h, _ = rbm.sample_h(v_batch, bidx_batch)
        v_recon, _ = rbm.sample_v(h, bidx_batch)

        orig_cat = v_batch.view(B, D, Q).argmax(dim=2)  # (B,D)
        recon_cat = v_recon.view(B, D, Q).argmax(dim=2)  # (B,D)

        mismatches = (orig_cat != recon_cat).float()  # (B,D)
        per_seq = mismatches.mean(dim=1)  # (B,) 1 配列ごと誤差率

    if reduction == "none":
        return per_seq  # Tensor[B]
    elif reduction == "sum":
        return per_seq.sum().item()  # float
    elif reduction == "mean":
        return per_seq.mean().item()  # float
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def reconstruction_error_single(
    rbm: SingleBetaRBM,
    v_batch: torch.Tensor,
    reduction: str = "mean",  # ★ 追加
) -> torch.Tensor | float:
    """
    SingleBetaRBM の再構成誤差
    """
    rbm.eval()
    B, D, Q = v_batch.size(0), rbm.D, rbm.Q

    with torch.no_grad():
        h, _ = rbm.sample_h(v_batch)
        v_recon, _ = rbm.sample_v(h)

        orig_cat = v_batch.view(B, D, Q).argmax(dim=2)
        recon_cat = v_recon.view(B, D, Q).argmax(dim=2)

        mismatches = (orig_cat != recon_cat).float()
        per_seq = mismatches.mean(dim=1)  # (B,)

    if reduction == "none":
        return per_seq
    elif reduction == "sum":
        return per_seq.sum().item()
    elif reduction == "mean":
        return per_seq.mean().item()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def random_subset_of_dataloader(loader: DataLoader, max_subset_size=1000):
    dataset = loader.dataset
    total_len = len(dataset)
    subset_size = max(1, min(total_len, max_subset_size))
    local_indices = list(range(total_len))
    random.shuffle(local_indices)
    chosen_indices = local_indices[:subset_size]
    subset_ds = Subset(dataset, chosen_indices)
    new_loader = DataLoader(
        subset_ds,
        batch_size=loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    return new_loader


# =====================================================================================
# 6‑B.  log‑sum‑exp 安定化版 : pseudo‑likelihood
# =====================================================================================

# def compute_pseudo_likelihood_incr(
#     rbm: BetaPottsRBM,
#     v_batch: torch.Tensor,
#     bidx_batch: torch.Tensor,
#     single_random_site: bool = True,
# ) -> float:
#     """
#     BetaPottsRBM 用 : 1 サイト (または全サイト) を入れ替える近似 ‑logPL。
#     log‑sum‑exp trick で exp オーバーフローを防ぐ。
#     """
#     rbm.eval()
#     B = v_batch.size(0)
#     D, Q = rbm.D, rbm.Q
#     v_3d = v_batch.view(B, D, Q)
#
#     log_prob_accum, denom_count = 0.0, 0
#     eps = 1e-12  # 端数用だが log_softmax 採用で通常は不要
#
#     with torch.no_grad():
#         all_betas = rbm.beta_schedule()
#         betas_for_batch = all_betas[bidx_batch]
#         lin_h = (v_batch @ rbm.W.view(D * Q, rbm.hidden_units)) + rbm.b_h  # shape: [B,H]
#         vbias_all = (v_3d * rbm.b_v).sum(dim=(1, 2))                       # shape: [B]
#
#         if single_random_site:
#             rand_sites = torch.randint(0, D, (B,), device=v_batch.device)
#
#             for b in range(B):
#                 beta_b = betas_for_batch[b]
#                 i_site = rand_sites[b].item()
#                 k_true = v_3d[b, i_site].argmax().item()
#
#                 # エネルギーの候補を作る
#                 E_candidates = []
#                 for k_cat in range(Q):
#                     if k_cat == k_true:
#                         # 元のエネルギー
#                         E_true = -(
#                             beta_b * vbias_all[b] + F.softplus(beta_b * lin_h[b]).sum()
#                         )
#                         E_candidates.append(E_true)
#                     else:
#                         delta_vb = (
#                             rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
#                         ).item()
#                         w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
#                         new_lin = lin_h[b] + w_diff
#                         E_new = -(
#                             beta_b * (vbias_all[b] + delta_vb)
#                             + F.softplus(beta_b * new_lin).sum()
#                         )
#                         E_candidates.append(E_new)
#
#                 logits = -torch.tensor(E_candidates, device=v_batch.device)  # −E
#                 log_probs = torch.log_softmax(logits, dim=0)                 # 安定化
#                 log_prob_accum += log_probs[k_true].item()
#                 denom_count += 1
#         else:
#             # 全サイト版
#             for b in range(B):
#                 beta_b = betas_for_batch[b]
#                 vb_orig = vbias_all[b]
#                 lin_h_b = lin_h[b]
#
#                 for i_site in range(D):
#                     k_true = v_3d[b, i_site].argmax().item()
#                     E_candidates = []
#                     for k_cat in range(Q):
#                         if k_cat == k_true:
#                             E_true = -(
#                                 beta_b * vb_orig + F.softplus(beta_b * lin_h_b).sum()
#                             )
#                             E_candidates.append(E_true)
#                         else:
#                             delta_vb = (
#                                 rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
#                             ).item()
#                             w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
#                             new_lin = lin_h_b + w_diff
#                             E_new = -(
#                                 beta_b * (vb_orig + delta_vb)
#                                 + F.softplus(beta_b * new_lin).sum()
#                             )
#                             E_candidates.append(E_new)
#
#                     logits = -torch.tensor(E_candidates, device=v_batch.device)
#                     log_probs = torch.log_softmax(logits, dim=0)
#                     log_prob_accum += log_probs[k_true].item()
#                     denom_count += 1
#
#     if denom_count == 0:
#         return 0.0
#     avg_log_prob = log_prob_accum / denom_count
#     return -avg_log_prob  # −logPL


def compute_pseudo_likelihood_incr(
    rbm: BetaPottsRBM,
    v_batch: torch.Tensor,
    bidx_batch: torch.Tensor,
    single_random_site: bool = True,
    reduction: str = "mean",  # ★ 追加
) -> float:
    """
    BetaPottsRBM 用 : 1 サイト (または全サイト) を入れ替える近似 ‑logPL。
    log‑sum‑exp trick で exp オーバーフローを防ぐ。
    """
    rbm.eval()
    B = v_batch.size(0)
    D, Q = rbm.D, rbm.Q
    v_3d = v_batch.view(B, D, Q)
    device = v_batch.device

    log_prob_accum = torch.zeros(B, device=device)
    denom_count = torch.zeros(B, device=device)

    # log_prob_accum, denom_count = 0.0, 0
    eps = 1e-12  # 端数用だが log_softmax 採用で通常は不要

    with torch.no_grad():
        all_betas = rbm.beta_schedule()
        betas_for_batch = all_betas[bidx_batch]
        lin_h = (
            v_batch @ rbm.W.view(D * Q, rbm.hidden_units)
        ) + rbm.b_h  # shape: [B,H]
        vbias_all = (v_3d * rbm.b_v).sum(dim=(1, 2))  # shape: [B]

        if single_random_site:
            rand_sites = torch.randint(0, D, (B,), device=v_batch.device)

            for b in range(B):
                beta_b = betas_for_batch[b]
                i_site = rand_sites[b].item()
                k_true = v_3d[b, i_site].argmax().item()

                # エネルギーの候補を作る
                E_candidates = []
                for k_cat in range(Q):
                    if k_cat == k_true:
                        # 元のエネルギー
                        E_true = -(
                            beta_b * vbias_all[b] + F.softplus(beta_b * lin_h[b]).sum()
                        )
                        E_candidates.append(E_true)
                    else:
                        delta_vb = (
                            rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
                        ).item()
                        w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
                        new_lin = lin_h[b] + w_diff
                        E_new = -(
                            beta_b * (vbias_all[b] + delta_vb)
                            + F.softplus(beta_b * new_lin).sum()
                        )
                        E_candidates.append(E_new)

                logits = -torch.tensor(E_candidates, device=v_batch.device)  # −E
                log_probs = torch.log_softmax(logits, dim=0)  # 安定化
                log_prob_accum[b] += log_probs[k_true].item()
                denom_count[b] += 1
        else:
            # 全サイト版
            for b in range(B):
                beta_b = betas_for_batch[b]
                vb_orig = vbias_all[b]
                lin_h_b = lin_h[b]

                for i_site in range(D):
                    k_true = v_3d[b, i_site].argmax().item()
                    E_candidates = []
                    for k_cat in range(Q):
                        if k_cat == k_true:
                            E_true = -(
                                beta_b * vb_orig + F.softplus(beta_b * lin_h_b).sum()
                            )
                            E_candidates.append(E_true)
                        else:
                            delta_vb = (
                                rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
                            ).item()
                            w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
                            new_lin = lin_h_b + w_diff
                            E_new = -(
                                beta_b * (vb_orig + delta_vb)
                                + F.softplus(beta_b * new_lin).sum()
                            )
                            E_candidates.append(E_new)

                    logits = -torch.tensor(E_candidates, device=v_batch.device)
                    log_probs = torch.log_softmax(logits, dim=0)
                    # log_prob_accum += log_probs[k_true].item()
                    # denom_count += 1
                    log_prob_accum[b] += log_probs[k_true].item()
                    denom_count[b] += 1

    denom_f = denom_count.to(dtype=log_prob_accum.dtype)
    per_seq = -log_prob_accum / torch.clamp(denom_f, min=1)  # shape = (B,)

    if reduction == "none":
        return per_seq  # Tensor[B]
    elif reduction == "sum":
        return per_seq.sum().item()  # float
    elif reduction == "mean":
        return per_seq.mean().item()  # float
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def compute_pseudo_likelihood_incr_single(
    rbm: SingleBetaRBM,
    v_batch: torch.Tensor,
    single_random_site: bool = True,
    reduction: str = "mean",  # ★ 追加
) -> float:
    """
    SingleBetaRBM 用 : 1 サイト (または全サイト) 入れ替え近似 ‑logPL。
    log‑sum‑exp trick で数値安定化。
    """
    rbm.eval()
    B = v_batch.size(0)
    D, Q = rbm.D, rbm.Q
    v_3d = v_batch.view(B, D, Q)
    device = v_batch.device

    log_prob_accum = torch.zeros(B, device=device)
    denom_count = torch.zeros(B, device=device)

    # log_prob_accum, denom_count = 0.0, 0
    eps = 1e-12

    with torch.no_grad():
        h_lin = (v_batch @ rbm.W.view(D * Q, rbm.hidden_units)) + rbm.b_h
        vbias_all = (v_3d * rbm.b_v).sum(dim=(1, 2))

        if single_random_site:
            rand_sites = torch.randint(0, D, (B,), device=v_batch.device)

            for b in range(B):
                i_site = rand_sites[b].item()
                k_true = v_3d[b, i_site].argmax().item()

                E_candidates = []
                for k_cat in range(Q):
                    if k_cat == k_true:
                        E_true = -(vbias_all[b] + F.softplus(h_lin[b]).sum())
                        E_candidates.append(E_true)
                    else:
                        delta_vb = (
                            rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
                        ).item()
                        w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
                        new_lin = h_lin[b] + w_diff
                        E_new = -(vbias_all[b] + delta_vb + F.softplus(new_lin).sum())
                        E_candidates.append(E_new)

                logits = -torch.tensor(E_candidates, device=v_batch.device)
                log_probs = torch.log_softmax(logits, dim=0)
                log_prob_accum[b] += log_probs[k_true].item()
                denom_count[b] += 1
        else:
            for b in range(B):
                for i_site in range(D):
                    k_true = v_3d[b, i_site].argmax().item()
                    E_candidates = []
                    for k_cat in range(Q):
                        if k_cat == k_true:
                            E_true = -(vbias_all[b] + F.softplus(h_lin[b]).sum())
                            E_candidates.append(E_true)
                        else:
                            delta_vb = (
                                rbm.b_v[i_site, k_cat] - rbm.b_v[i_site, k_true]
                            ).item()
                            w_diff = rbm.W[i_site, k_cat] - rbm.W[i_site, k_true]
                            new_lin = h_lin[b] + w_diff
                            E_new = -(
                                vbias_all[b] + delta_vb + F.softplus(new_lin).sum()
                            )
                            E_candidates.append(E_new)

                    logits = -torch.tensor(E_candidates, device=v_batch.device)
                    log_probs = torch.log_softmax(logits, dim=0)
                    log_prob_accum[b] += log_probs[k_true].item()
                    denom_count[b] += 1

    # if denom_count == 0:
    #     return 0.0
    # avg_log_prob = log_prob_accum / denom_count
    # return -avg_log_prob  # −logPL
    denom_f = denom_count.to(dtype=log_prob_accum.dtype)
    per_seq = -log_prob_accum / torch.clamp(denom_f, min=1)
    if reduction == "none":
        return per_seq
    elif reduction == "sum":
        return per_seq.sum().item()
    elif reduction == "mean":
        return per_seq.mean().item()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def compute_distribution_metrics(
    data_count: Dict[str, float], model_count: Dict[str, float], eps=1e-12
):
    all_keys = set(data_count.keys()) | set(model_count.keys())

    data_vals = []
    model_vals = []
    for k in all_keys:
        data_vals.append(data_count.get(k, 0.0))
        model_vals.append(model_count.get(k, 0.0))

    sum_data = sum(data_vals) + eps * len(data_vals)
    sum_model = sum(model_vals) + eps * len(model_vals)

    p = [(v + eps) / sum_data for v in data_vals]
    q = [(v + eps) / sum_model for v in model_vals]

    # L1, L2
    L1 = 0.0
    L2_sq = 0.0
    for i in range(len(p)):
        diff = p[i] - q[i]
        L1 += abs(diff)
        L2_sq += diff * diff
    L2 = np.sqrt(L2_sq)

    # KL, JS
    KL_pq = 0.0
    KL_qp = 0.0
    for i in range(len(p)):
        if p[i] > 0 and q[i] > 0:
            KL_pq += p[i] * np.log(p[i] / q[i])
        if q[i] > 0 and p[i] > 0:
            KL_qp += q[i] * np.log(q[i] / p[i])

    m = [(p[i] + q[i]) / 2.0 for i in range(len(p))]
    KL_pm = 0.0
    KL_qm = 0.0
    for i in range(len(p)):
        if p[i] > 0 and m[i] > 0:
            KL_pm += p[i] * np.log(p[i] / m[i])
        if q[i] > 0 and m[i] > 0:
            KL_qm += q[i] * np.log(q[i] / m[i])
    JS = 0.5 * (KL_pm + KL_qm)

    return {"L1": L1, "L2": float(L2), "KL": KL_pq, "JS": JS}


def sample_from_rbm(
    rbm: BetaPottsRBM, beta_idx: int, num_samples=1000, burn_in=50, device="cpu"
):
    rbm.eval()
    D, Q = rbm.D, rbm.Q
    init_v = torch.zeros(num_samples, D * Q, device=device)
    for i in range(num_samples):
        for d in range(D):
            cat = torch.randint(0, Q, (1,), device=device)
            init_v[i, d * Q + cat] = 1.0

    v_samp = init_v.clone()
    with torch.no_grad():
        for _ in range(burn_in):
            v_samp, _ = rbm(
                v_samp,
                torch.full((num_samples,), beta_idx, device=device, dtype=torch.long),
            )
    return v_samp.cpu()


def plot_top_n_patterns_bar_chart(
    data_count: Dict[str, float],
    model_count: Dict[str, float],
    top_n: int,
    figure_title: str,
    out_png_path: str,
    train_seq_set: Set[str],
    test_seq_set: Set[str],
):
    total_data = sum(data_count.values())
    total_model = sum(model_count.values())
    eps = 1e-12

    # 1. Dataでtop n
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

    # 2. Modelでtop n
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
    ax_left = axes[0]
    x_left = np.arange(len(labels_data_side))
    width = 0.4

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

    ax_right = axes[1]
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


def print_top_n_patterns(
    data_count: Dict[str, float], model_count: Dict[str, float], top_n=10, out_file=None
):
    output_lines = []
    total_data = sum(data_count.values())
    total_model = sum(model_count.values())
    sorted_data = sorted(data_count.items(), key=lambda x: x[1], reverse=True)

    output_lines.append(f"[Top {top_n} by data freq]")
    for i in range(min(top_n, len(sorted_data))):
        seq, c_d = sorted_data[i]
        c_m = model_count.get(seq, 0.0)
        rate_d = (c_d / total_data) * 100 if total_data > 0 else 0.0
        rate_m = (c_m / total_model) * 100 if total_model > 0 else 0.0
        output_lines.append(
            f"  {seq}, data={c_d:.2f}({rate_d:.2f}%), model={c_m:.2f}({rate_m:.2f}%)"
        )

    output_str = "\n".join(output_lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str)


def print_top_n_patterns_by_model(
    model_count: Dict[str, float], data_count: Dict[str, float], top_n=10, out_file=None
):
    output_lines = []
    total_model = sum(model_count.values())
    total_data = sum(data_count.values())
    sorted_by_model = sorted(model_count.items(), key=lambda x: x[1], reverse=True)

    output_lines.append(f"[Top {top_n} by model freq]")
    for i in range(min(top_n, len(sorted_by_model))):
        seq, c_m = sorted_by_model[i]
        c_d = data_count.get(seq, 0.0)
        rate_m = (c_m / total_model) * 100 if total_model > 0 else 0.0
        rate_d = (c_d / total_data) * 100 if total_data > 0 else 0.0
        output_lines.append(
            f"  {seq}, model={c_m:.2f}({rate_m:.2f}%), data={c_d:.2f}({rate_d:.2f}%)"
        )

    output_str = "\n".join(output_lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str)


def build_round_to_seq_map(dataset: RnaSeqBetaDataset) -> Dict[int, Set[str]]:
    round_to_seq = defaultdict(set)
    for i in range(len(dataset)):
        oh, bidx, rc, seq_str = dataset.get_full_record(i)
        round_to_seq[bidx].add(seq_str)
    return round_to_seq


def build_data_counts_map(
    dataset: RnaSeqBetaDataset, round_list: List[int], indices: List[int]
) -> List[Dict[str, float]]:
    data_count_map = [defaultdict(float) for _ in round_list]
    for i in indices:
        oh, bidx, rc, seq_str = dataset.get_full_record(i)
        data_count_map[bidx][seq_str] += rc
    return data_count_map


# ---------- シングルRBM用: roundごとの分布比較 ----------


def sample_from_single_rbm(
    rbm: SingleBetaRBM, num_samples=1000, burn_in=50, device="cpu"
):
    """
    SingleBetaRBMからサンプリング
    """
    rbm.eval()
    D, Q = rbm.D, rbm.Q
    init_v = torch.zeros(num_samples, D * Q, device=device)
    with torch.no_grad():
        for i in range(num_samples):
            for d in range(D):
                cat = torch.randint(0, Q, (1,), device=device)
                init_v[i, d * Q + cat] = 1.0
        v_samp = init_v.clone()
        for _ in range(burn_in):
            v_samp, _ = rbm(v_samp)
    return v_samp.cpu()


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

            print_top_n_patterns(data_c, model_c, top_n=top_n, out_file=output_file)
            print_top_n_patterns_by_model(
                model_c, data_c, top_n=top_n, out_file=output_file
            )

            dist_metrics = compute_distribution_metrics(data_c, model_c)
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


# ---------- シングルRBM用: Free Energy ヒスト ----------
def compute_free_energy_for_loader_singleRBM(
    rbm: SingleBetaRBM, data_loader: DataLoader, device: str, max_samples=1000
):
    """
    train/test ローダから max_samples サブセットを得て free_energy を計算し返す
    """
    rbm.eval()
    energies = []
    sample_cnt = 0

    with torch.no_grad():
        for v_batch, _ in data_loader:
            B_ = v_batch.size(0)
            v_batch = v_batch.to(device)
            fe = rbm.free_energy(v_batch)
            energies.extend(fe.cpu().tolist())
            sample_cnt += B_
            if sample_cnt >= max_samples:
                break
    return energies


def compute_free_energy_for_random_data_singleRBM(
    rbm: SingleBetaRBM, D: int, Q: int, device: str, num_samples=1000
):
    """
    ランダムな可視層状態で free_energy を計算する (SingleBetaRBM)
    """
    rbm.eval()
    v_rand = torch.zeros(num_samples, D * Q, device=device)
    with torch.no_grad():
        for i in range(num_samples):
            for d in range(D):
                cat = torch.randint(0, Q, (1,), device=device)
                v_rand[i, d * Q + cat] = 1.0
        fe = rbm.free_energy(v_rand)
    return fe.cpu().tolist()


def plot_free_energy_histogram_singleBeta(
    train_energies: List[float],
    test_energies: List[float],
    rand_energies: List[float],
    epoch: int,
    out_dir: str,
    bins: int = 50,
):
    """
    SingleBetaRBM用の Free Energy ヒスト: train/test/random の3種を重ねる
    """
    plt.figure(figsize=(8, 6))
    train_data = np.array(train_energies)
    test_data = np.array(test_energies)
    rand_data = np.array(rand_energies)
    all_data = (
        np.concatenate([train_data, test_data, rand_data])
        if len(train_data) + len(test_data) + len(rand_data) > 0
        else []
    )

    if len(all_data) == 0:
        plt.close()
        return

    data_min = all_data.min()
    data_max = all_data.max()
    if data_min == data_max:
        data_min -= 0.5
        data_max += 0.5
    bins_array = np.linspace(data_min, data_max, bins + 1)

    if len(train_data) > 0:
        w_train = np.ones(len(train_data)) * 100.0 / len(train_data)
        plt.hist(
            train_data, bins=bins_array, alpha=0.5, label="Train Data", weights=w_train
        )
    if len(test_data) > 0:
        w_test = np.ones(len(test_data)) * 100.0 / len(test_data)
        plt.hist(
            test_data, bins=bins_array, alpha=0.5, label="Test Data", weights=w_test
        )
    if len(rand_data) > 0:
        w_rand = np.ones(len(rand_data)) * 100.0 / len(rand_data)
        plt.hist(
            rand_data, bins=bins_array, alpha=0.5, label="Random Data", weights=w_rand
        )

    plt.xlabel("Free Energy")
    plt.ylabel("Percentage (%)")
    plt.title(f"SingleBetaRBM Free Energy Dist. (Epoch={epoch})")
    plt.legend()
    plt.grid(True)

    out_path = os.path.join(out_dir, f"single_rbm_free_energy_hist_epoch_{epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved singleRBM free energy histogram => {out_path}")


# ---------- 各種プロット (BetaPottsRBM 用) ----------
def print_distribution_comparison(
    rbm: BetaPottsRBM,
    data_counts_map: List[Dict[str, float]],
    round_list: List[int],
    output_file: str,
    samples_per_round: int,
    device: str,
    top_n: int,
    epoch: int,
    train_data_counts_map: List[Dict[str, float]],
    test_data_counts_map: List[Dict[str, float]],
) -> List[Dict[str, float]]:
    all_betas = rbm.beta_schedule().detach().cpu().numpy()

    with open(output_file, "w") as f:
        f.write("=== Distribution Comparison ===\n\n")
        for i, r_ in enumerate(round_list):
            f.write(f" round={r_}, beta_idx={i}, Beta={all_betas[i]:.4f}\n")

    model_counts_map = [defaultdict(float) for _ in range(len(round_list))]

    for bidx in range(len(round_list)):
        v_samps = sample_from_rbm(
            rbm, bidx, num_samples=samples_per_round, burn_in=50, device=device
        )
        for i in range(samples_per_round):
            seq_i = onehot_to_rna_seq(v_samps[i])
            model_counts_map[bidx][seq_i] += 1.0

    metrics_by_round = [None] * len(round_list)
    with open(output_file, "a") as f:
        f.write(f"\n[Compare top {top_n} patterns]\n")
        for bidx in range(len(round_list)):
            r_ = round_list[bidx]
            f.write(f"\n--- Round={r_} => beta_idx={bidx} ---\n")

            print_top_n_patterns(
                data_counts_map[bidx],
                model_counts_map[bidx],
                top_n=top_n,
                out_file=output_file,
            )
            print_top_n_patterns_by_model(
                model_counts_map[bidx],
                data_counts_map[bidx],
                top_n=top_n,
                out_file=output_file,
            )

            dist_metrics = compute_distribution_metrics(
                data_counts_map[bidx], model_counts_map[bidx]
            )
            metrics_by_round[bidx] = dist_metrics
            f.write("[Distribution metrics]\n")
            for k, v_ in dist_metrics.items():
                f.write(f"  {k} = {v_:.6f}\n")

            fig_title = (
                f"Round {r_} (beta_idx={bidx}) - Top {top_n} patterns (Epoch={epoch})"
            )
            hist_png = os.path.join(
                os.path.dirname(output_file),
                f"hist_top_{top_n}_round_{r_}_beta_{bidx}_epoch_{epoch}.png",
            )

            train_seq_set = set(train_data_counts_map[bidx].keys())
            test_seq_set = set(test_data_counts_map[bidx].keys())

            plot_top_n_patterns_bar_chart(
                data_count=data_counts_map[bidx],
                model_count=model_counts_map[bidx],
                top_n=top_n,
                figure_title=fig_title,
                out_png_path=hist_png,
                train_seq_set=train_seq_set,
                test_seq_set=test_seq_set,
            )

    return metrics_by_round


def compute_free_energy_for_loader_by_beta_subset(
    rbm: BetaPottsRBM,
    data_loader: DataLoader,
    device: str,
    max_samples_per_beta: int = 1000,
):
    rbm.eval()
    from collections import defaultdict

    energies_by_beta = defaultdict(list)
    sample_counts = defaultdict(int)

    with torch.no_grad():
        for v_batch, bidx_batch in data_loader:
            v_batch = v_batch.to(device)
            bidx_batch = bidx_batch.to(device)
            fe = rbm.free_energy(v_batch, bidx_batch)
            fe_cpu = fe.cpu().numpy()
            bidx_cpu = bidx_batch.cpu().numpy()
            for i, val_ in enumerate(fe_cpu):
                b_ = bidx_cpu[i]
                if sample_counts[b_] < max_samples_per_beta:
                    energies_by_beta[b_].append(val_)
                    sample_counts[b_] += 1

            if all(cnt >= max_samples_per_beta for cnt in sample_counts.values()):
                break

    return energies_by_beta


def compute_free_energy_for_random_data_by_beta(
    rbm: BetaPottsRBM, num_samples: int, D: int, Q: int, bidx: int, device: str
):
    rbm.eval()
    with torch.no_grad():
        v_rand = torch.zeros(num_samples, D * Q, device=device)
        for i in range(num_samples):
            for d in range(D):
                cat = torch.randint(0, Q, (1,), device=device)
                v_rand[i, d * Q + cat] = 1.0
        bidx_t = torch.full((num_samples,), bidx, dtype=torch.long, device=device)
        fe = rbm.free_energy(v_rand, bidx_t)
        return fe.cpu().tolist()


def plot_free_energy_histogram_by_beta(
    energies_train_by_beta,
    energies_test_by_beta,
    energies_rand_by_beta,
    epoch: int,
    out_dir: str,
    bins: int = 50,
):
    beta_indices = sorted(energies_train_by_beta.keys())
    for bidx in beta_indices:
        plt.figure(figsize=(8, 6))

        train_data = np.array(energies_train_by_beta[bidx])
        test_data = np.array(energies_test_by_beta[bidx])
        rand_data = np.array(energies_rand_by_beta[bidx])

        all_data = np.concatenate([train_data, test_data, rand_data])
        if len(all_data) == 0:
            plt.close()
            continue

        data_min = all_data.min()
        data_max = all_data.max()
        if data_min == data_max:
            data_min -= 0.5
            data_max += 0.5

        bins_array = np.linspace(data_min, data_max, bins + 1)

        if len(train_data) > 0:
            train_weights = np.ones(len(train_data)) * 100.0 / len(train_data)
            plt.hist(
                train_data,
                bins=bins_array,
                alpha=0.5,
                label="Train Data",
                weights=train_weights,
            )
        if len(test_data) > 0:
            test_weights = np.ones(len(test_data)) * 100.0 / len(test_data)
            plt.hist(
                test_data,
                bins=bins_array,
                alpha=0.5,
                label="Test Data",
                weights=test_weights,
            )
        if len(rand_data) > 0:
            rand_weights = np.ones(len(rand_data)) * 100.0 / len(rand_data)
            plt.hist(
                rand_data,
                bins=bins_array,
                alpha=0.5,
                label="Random Data",
                weights=rand_weights,
            )

        plt.xlabel("Free Energy")
        plt.ylabel("Percentage (%)")
        plt.title(f"Free Energy Dist. (Beta={bidx}, Epoch={epoch})")
        plt.legend()

        plt.tight_layout()
        out_path = os.path.join(
            out_dir, f"free_energy_hist_beta_{bidx}_epoch_{epoch}.png"
        )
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
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes = axes.flatten()

    # 1) CD Loss
    ax = axes[0]
    ax.plot(epoch_list, train_loss_list, marker="o", label="Train Loss")
    ax.plot(epoch_list, test_loss_list, marker="s", label="Test Loss")
    ax.set_title("CD Loss vs Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True)
    ax.legend()

    # 2) Reconstruction Error
    ax = axes[1]
    ax.plot(epoch_list, train_recon_list, marker="o", label="Train Recon")
    ax.plot(epoch_list, test_recon_list, marker="s", label="Test Recon")
    ax.set_title("Reconstruction Error vs Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error")
    ax.grid(True)
    ax.legend()

    # 3) Pseudo-likelihood
    ax = axes[2]
    ax.plot(epoch_list, train_pl_list, marker="o", label="Train -logPL")
    ax.plot(epoch_list, test_pl_list, marker="s", label="Test -logPL")
    ax.set_title("Pseudo-Likelihood vs Epoch")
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
    if len(distribution_metrics_history) == 0:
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
                if ep not in distribution_metrics_history:
                    continue
                dist_list = distribution_metrics_history[ep]
                if dist_list[bidx] is not None:
                    val_list.append(dist_list[bidx][metric])
                    ep_list.append(ep)
            if len(ep_list) > 0:
                ax.plot(ep_list, val_list, marker="o", label=f"Round={r_}")

        ax.set_title(f"{metric} over Epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved distribution metrics history => {out_path}")


def plot_beta_history(
    betas_history: List[Tuple[int, np.ndarray]], out_dir: str, current_epoch: int
):
    if not betas_history:
        return
    epochs = [x[0] for x in betas_history]
    betas_list = [x[1] for x in betas_history]
    betas_stacked = np.vstack(betas_list)
    num_betas = betas_stacked.shape[1]

    plt.figure(figsize=(8, 6))
    for i in range(num_betas):
        plt.plot(epochs, betas_stacked[:, i], marker="o", label=f"beta_{i}")
    plt.xlabel("Epoch")
    plt.ylabel("Beta Value")
    plt.title("Beta Schedule History")
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(out_dir, f"beta_schedule_history_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved beta schedule history => {out_path}")


def plot_rbm_params_stats(
    params_history: List[Tuple[int, float, float, float]],
    out_dir: str,
    current_epoch: int,
):
    if not params_history:
        return
    epochs = [x[0] for x in params_history]
    w_vals = [x[1] for x in params_history]
    bv_vals = [x[2] for x in params_history]
    bh_vals = [x[3] for x in params_history]

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, w_vals, marker="o", label="|W| mean")
    plt.plot(epochs, bv_vals, marker="s", label="|b_v| mean")
    plt.plot(epochs, bh_vals, marker="^", label="|b_h| mean")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Value")
    plt.title("RBM Parameter Stats (mean of absolute values)")
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(out_dir, f"rbm_params_stats_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved RBM params stats => {out_path}")


def compute_round_wise_recon_and_pl(
    rbm,
    dataset,
    indices,
    device,
    round_list,
    cd_steps=1,
    random_site=True,
    batch_size=512,
):
    recon_dict = {}
    pl_dict = {}
    rbm.eval()

    for r_ in round_list:
        round_idx = dataset.round_to_idx[r_]
        indices_this_round = []
        for idx in indices:
            oh_, bidx, rc_, seq_ = dataset.get_full_record(idx)
            if bidx == round_idx:
                indices_this_round.append(idx)

        if len(indices_this_round) == 0:
            recon_dict[r_] = None
            pl_dict[r_] = None
            continue

        subset_ds = Subset(dataset, indices_this_round)
        loader = DataLoader(
            subset_ds, batch_size=batch_size, shuffle=False, drop_last=False
        )

        sum_recon = 0.0
        cnt_recon = 0
        sum_pl = 0.0
        cnt_pl = 0

        with torch.no_grad():
            for v_batch, bidx_batch in loader:
                B_ = v_batch.size(0)
                v_batch = v_batch.to(device)
                bidx_batch = bidx_batch.to(device)

                err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                sum_recon += err_ * B_
                cnt_recon += B_

                pl_ = compute_pseudo_likelihood_incr(
                    rbm, v_batch, bidx_batch, single_random_site=random_site
                )
                sum_pl += pl_ * B_
                cnt_pl += B_

        if cnt_recon > 0:
            recon_dict[r_] = sum_recon / cnt_recon
        else:
            recon_dict[r_] = None

        if cnt_pl > 0:
            pl_dict[r_] = sum_pl / cnt_pl
        else:
            pl_dict[r_] = None

    return recon_dict, pl_dict


def plot_round_wise_metrics_history(
    round_list: List[int],
    round_recon_history_train: Dict[int, Dict[int, float]],
    round_recon_history_test: Dict[int, Dict[int, float]],
    round_pl_history_train: Dict[int, Dict[int, float]],
    round_pl_history_test: Dict[int, Dict[int, float]],
    out_path: str,
):
    if not round_recon_history_train:
        return
    epochs_sorted = sorted(
        set(round_recon_history_train.keys()) | set(round_recon_history_test.keys())
    )
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_left, ax_right = axes

    for idx, r_ in enumerate(round_list):
        c = colors[idx]
        ep_list_tr, val_list_tr = [], []
        ep_list_te, val_list_te = [], []
        for ep in epochs_sorted:
            if ep in round_recon_history_train and r_ in round_recon_history_train[ep]:
                val_tr = round_recon_history_train[ep][r_]
                if val_tr is not None:
                    ep_list_tr.append(ep)
                    val_list_tr.append(val_tr)
        for ep in epochs_sorted:
            if ep in round_recon_history_test and r_ in round_recon_history_test[ep]:
                val_te = round_recon_history_test[ep][r_]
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
    ax_left.set_title("Round-wise Reconstruction Error")
    ax_left.set_xlabel("Epoch")
    ax_left.set_ylabel("Error")
    ax_left.grid(True)
    h1, l1 = ax_left.get_legend_handles_labels()
    by_label = dict(zip(l1, h1))
    ax_left.legend(by_label.values(), by_label.keys())

    for idx, r_ in enumerate(round_list):
        c = colors[idx]
        ep_list_tr, val_list_tr = [], []
        ep_list_te, val_list_te = [], []
        for ep in epochs_sorted:
            if ep in round_pl_history_train and r_ in round_pl_history_train[ep]:
                val_tr = round_pl_history_train[ep][r_]
                if val_tr is not None:
                    ep_list_tr.append(ep)
                    val_list_tr.append(val_tr)
        for ep in epochs_sorted:
            if ep in round_pl_history_test and r_ in round_pl_history_test[ep]:
                val_te = round_pl_history_test[ep][r_]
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

    ax_right.set_title("Round-wise -Log Pseudo-Likelihood")
    ax_right.set_xlabel("Epoch")
    ax_right.set_ylabel("-Log PL")
    ax_right.grid(True)
    h2, l2 = ax_right.get_legend_handles_labels()
    by_label2 = dict(zip(l2, h2))
    ax_right.legend(by_label2.values(), by_label2.keys())
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved round-wise metrics => {out_path}")


def compute_nucleotide_marginal_weighted(
    seq_records: List[Tuple[str, float]], D: int
) -> np.ndarray:
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    count_mat = np.zeros((D, 4), dtype=np.float64)
    for seq, w in seq_records:
        for i, base in enumerate(seq):
            if base in mapping:
                count_mat[i, mapping[base]] += w
    total_counts = count_mat.sum(axis=1, keepdims=True)
    total_counts[total_counts == 0] = 1e-12
    dist = count_mat / total_counts
    return dist


def plot_marginal_distribution_comparison(
    data_dist: np.ndarray,
    model_dist: np.ndarray,
    out_path: str,
    title: str = "Nucleotide Marginal Distribution",
):
    D = data_dist.shape[0]
    fig, ax = plt.subplots(figsize=(max(10, D * 0.3), 6))
    x_pos = np.arange(D)

    bar_width = 0.2
    nucleotides = ["A", "C", "G", "U"]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for j in range(4):
        offset = (j - 1.5) * bar_width
        label_data = f"Data {nucleotides[j]}"
        label_model = f"Model {nucleotides[j]}"

        ax.bar(
            x_pos + offset,
            data_dist[:, j] * 100.0,
            bar_width * 0.5,
            color=colors[j],
            alpha=0.5,
            label=label_data,
        )
        ax.bar(
            x_pos + offset + bar_width * 0.5,
            model_dist[:, j] * 100.0,
            bar_width * 0.5,
            color=colors[j],
            alpha=0.9,
            label=label_model,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(i) for i in range(D)], rotation=90)
    ax.set_xlabel("Position")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(title)
    ax.grid(True)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved marginal distribution plot => {out_path}")


def plot_marginal_distribution_comparison_by_round(
    rbm,
    dataset: RnaSeqBetaDataset,
    round_list: List[int],
    out_dir: str,
    epoch: int,
    device: str,
    num_samples: int = 2000,
    burn_in: int = 50,
    file_prefix: str = "",  # ← 追加：ファイル名に付けるプレフィックス
):
    """
    各ラウンドについて Data vs Model の 1 文字マージナル分布を比較・保存する。
    SingleBetaRBM / BetaPottsRBM の両方をサポート。
      * BetaPottsRBM → ラウンド毎に beta_idx を使って Gibbs サンプリング
      * SingleBetaRBM → beta 依存しないため同一モデルでサンプリング
    `file_prefix` を与えると保存ファイル名の先頭に付ける。
    """
    rbm.eval()
    D = dataset.get_mode_length()

    for r_ in round_list:
        round_idx = dataset.round_to_idx[r_]

        # ---------- Data 側マージナル ----------
        data_seq_with_weight = [
            (seq_str, rc)
            for (_, bidx, rc, seq_str) in dataset.data_list
            if bidx == round_idx
        ]
        if not data_seq_with_weight:
            continue
        data_marginal = compute_nucleotide_marginal_weighted(data_seq_with_weight, D)

        # ---------- Model 側サンプル ----------
        if isinstance(rbm, BetaPottsRBM):
            # マルチβ RBM：beta_idx = round_idx を指定
            v_samples = sample_from_rbm(
                rbm,
                beta_idx=round_idx,
                num_samples=num_samples,
                burn_in=burn_in,
                device=device,
            )
        else:
            # SingleBetaRBM
            v_samples = sample_from_single_rbm(
                rbm,
                num_samples=num_samples,
                burn_in=burn_in,
                device=device,
            )

        model_seq_with_weight = [
            (onehot_to_rna_seq(v_samples[i]), 1.0) for i in range(num_samples)
        ]
        model_marginal = compute_nucleotide_marginal_weighted(model_seq_with_weight, D)

        # ---------- プロット ----------
        out_path = os.path.join(
            out_dir,
            f"{file_prefix}marginal_round_{r_}_epoch_{epoch}.png",  # ← prefix 反映
        )
        plot_marginal_distribution_comparison(
            data_dist=data_marginal,
            model_dist=model_marginal,
            out_path=out_path,
            title=f"Nucleotide Marginal Round={r_} (Epoch={epoch})",
        )


def plot_timing_memory_history(
    epoch_list: List[int],
    epoch_time_list: List[float],
    step_time_list: List[float],
    mem_alloc_list: List[float],
    mem_reserved_list: List[float],
    out_path: str,
):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    ax1, ax2 = axes

    ax1.plot(epoch_list, epoch_time_list, marker="o", label="Epoch Time (sec)")
    ax1.plot(epoch_list, step_time_list, marker="s", label="Step Time (ms/step)")
    ax1.set_title("Training Time per Epoch / per Step")
    ax1.set_xlabel("Epoch")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(epoch_list, mem_alloc_list, marker="o", label="GPU Alloc (MB)")
    ax2.plot(epoch_list, mem_reserved_list, marker="s", label="GPU Reserved (MB)")
    ax2.set_title("GPU Memory Usage")
    ax2.set_xlabel("Epoch")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved timing & memory usage history => {out_path}")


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
        oh, bidx, rc, seq_str = dataset.get_full_record(i)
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
# 8. メインルーチン
# =====================================================================================
def main(resume=True):
    # -----------------------------
    # 1) 設定パラメータ
    # -----------------------------
    # data_dir = "./toy_data_10_log"  # CSV のあるディレクトリ
    # data_dir = "./toy_data_10"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_20"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_30"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_40"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./rna_csv"  # <- データフォルダ（CSVがある場所）
    data_dir = "./rna_csv_log"  # <- データフォルダ（CSVがある場所）
    split_file = os.path.join(data_dir, "split_info.json")

    # 事前学習関連
    # epochs_pre = 20000
    epochs_pre = 0
    # epochs_pre = 100
    cd_k_pre = 2
    N_top_pretrain = 100000

    # 本学習関連
    epochs_main = 20000
    # epochs_main = 0
    cd_steps_main = 2
    use_pcd = True
    lr_main = 5e-4
    # lr_main = 1e-2
    lr_beta = lr_main

    # reg_lambda = 1e-3
    reg_lambda = 1e-2
    beta_reg_lambda = 1e-6
    beta_dist_reg_lambda = 0.0
    hidden_units_factor = 8
    batch_size = 8192

    param_str = (
        f"lrMain_{lr_main}_lrBeta_{lr_beta}_reg_{reg_lambda}"
        f"_betaReg_{beta_reg_lambda}_distReg_{beta_dist_reg_lambda}"
        f"_epochsMain_{epochs_main}_epochsPre_{epochs_pre}"
        f"_cd_{cd_steps_main}_usePCD_{use_pcd}"
        f"_NHU_{hidden_units_factor}"
    )
    output_dir = os.path.join(data_dir, f"Result_{param_str}")
    os.makedirs(output_dir, exist_ok=True)

    # OneCycleLR
    pct_start = 0.15
    div_factor = 10.0
    final_div_factor = 1e2

    # resume チェックポイント
    ckpt_pattern = os.path.join(output_dir, "checkpoint_epoch_*.pth")

    # -----------------------------
    # 2) データセット読み込み
    # -----------------------------
    torch.manual_seed(1234)
    np.random.seed(1234)
    random.seed(1234)

    dataset = RnaSeqBetaDataset(data_dir)
    device = pick_free_gpu()
    print(f"[INFO] device={device}")

    D = dataset.get_mode_length()
    Q = 4
    num_betas = dataset.get_num_betas()
    round_list = dataset.get_rounds_sorted()
    print(f"[INFO] round_list={round_list}, num_betas={num_betas}")

    # (A) train/test 分割情報を読み込み or 生成し、ファイル保存
    train_seqs, test_seqs = prepare_train_test_split(
        dataset=dataset, split_file=split_file, test_fraction=0.1, random_seed=1234
    )

    # (B) Dataset の全レコードを走査し、train/test 用のindexを振り分け
    train_indices = []
    test_indices = []
    for i in range(len(dataset)):
        oh, bidx, rc, seq_str = dataset.get_full_record(i)
        if seq_str in test_seqs:
            test_indices.append(i)
        else:
            train_indices.append(i)

    ds_train = Subset(dataset, train_indices)
    ds_test = Subset(dataset, test_indices)

    train_weights = [dataset.weights[i] for i in train_indices]
    test_weights = [dataset.weights[i] for i in test_indices]

    sample_count_train = (len(train_indices) // batch_size + 1) * batch_size
    sample_count_test = (len(test_indices) // batch_size + 1) * batch_size

    sampler_train = WeightedRandomSampler(
        train_weights, num_samples=sample_count_train, replacement=True
    )
    sampler_test = WeightedRandomSampler(
        test_weights, num_samples=sample_count_test, replacement=True
    )

    train_loader = DataLoader(
        ds_train, batch_size=batch_size, sampler=sampler_train, drop_last=False
    )
    test_loader = DataLoader(
        ds_test, batch_size=batch_size, sampler=sampler_test, drop_last=False
    )

    # ラウンド別 read_counts の総和（Train/Test）
    # => round_weight_train[i], round_weight_test[i]
    round_weight_train = [0.0] * num_betas
    round_weight_test = [0.0] * num_betas
    for idx in train_indices:
        oh_, b_, rc_, seq_ = dataset.get_full_record(idx)
        round_weight_train[b_] += rc_
    for idx in test_indices:
        oh_, b_, rc_, seq_ = dataset.get_full_record(idx)
        round_weight_test[b_] += rc_

    # Data counts (全体ラウンドごと)
    data_counts_map_all = [defaultdict(float) for _ in range(num_betas)]
    for oh, bidx, rc, seq_str in dataset.data_list:
        data_counts_map_all[bidx][seq_str] += rc

    # train/test それぞれのラウンドごと read_counts 分布
    train_data_counts_map = [defaultdict(float) for _ in range(num_betas)]
    for idx in train_indices:
        oh, bidx, rc, seq_str = dataset.get_full_record(idx)
        train_data_counts_map[bidx][seq_str] += rc

    test_data_counts_map = [defaultdict(float) for _ in range(num_betas)]
    for idx in test_indices:
        oh, bidx, rc, seq_str = dataset.get_full_record(idx)
        test_data_counts_map[bidx][seq_str] += rc

    # -----------------------------
    # 3) 事前学習 SingleBetaRBM 用サブセット
    # -----------------------------
    r_final = max(round_list)
    final_idx = dataset.round_to_idx[r_final]
    final_records_train = []
    for i in range(len(dataset)):
        oh_, b_, rc_, seq_ = dataset.get_full_record(i)
        # 最終ラウンドかつ train のみに限定
        if b_ == final_idx and (seq_ in train_seqs):
            final_records_train.append((seq_, rc_))
    final_records_train.sort(key=lambda x: x[1], reverse=True)
    N_top = min(len(final_records_train), N_top_pretrain)
    final_records_top_train = final_records_train[:N_top]

    seq_to_idx = {}
    for i in train_indices:
        oh_, b_, rc_, s_ = dataset.get_full_record(i)
        seq_to_idx[s_] = i

    final_top_indices_train = []
    for seq_, rc_ in final_records_top_train:
        if seq_ in seq_to_idx:
            final_top_indices_train.append(seq_to_idx[seq_])
    ds_final_top_train = Subset(dataset, final_top_indices_train)
    weights_final_top_train = [dataset.weights[idx] for idx in final_top_indices_train]
    sampler_final_top_train = WeightedRandomSampler(
        weights_final_top_train,
        num_samples=len(weights_final_top_train) * 5,
        replacement=True,
    )
    loader_final_top_train = DataLoader(
        ds_final_top_train,
        batch_size=batch_size,
        sampler=sampler_final_top_train,
        drop_last=False,
    )

    # Test 側(最終ラウンド)
    final_records_test = []
    for i in range(len(dataset)):
        oh_, b_, rc_, seq_ = dataset.get_full_record(i)
        if b_ == final_idx and (seq_ in test_seqs):
            final_records_test.append((seq_, rc_))
    final_records_test.sort(key=lambda x: x[1], reverse=True)
    N_top_test = min(len(final_records_test), N_top_pretrain)
    final_records_top_test = final_records_test[:N_top_test]
    seq_to_idx_test = {}
    for i in test_indices:
        oh_, b_, rc_, s_ = dataset.get_full_record(i)
        seq_to_idx_test[s_] = i
    final_top_indices_test = []
    for seq_, rc_ in final_records_top_test:
        if seq_ in seq_to_idx_test:
            final_top_indices_test.append(seq_to_idx_test[seq_])
    ds_final_top_test = Subset(dataset, final_top_indices_test)
    weights_final_top_test = [dataset.weights[idx] for idx in final_top_indices_test]
    sampler_final_top_test = WeightedRandomSampler(
        weights_final_top_test,
        num_samples=len(weights_final_top_test) * 5,
        replacement=True,
    )
    loader_final_top_test = DataLoader(
        ds_final_top_test,
        batch_size=batch_size,
        sampler=sampler_final_top_test,
        drop_last=False,
    )

    # ログ保存用
    pretrain_epoch_list = []

    # =====================================================================================
    # 追加： SingleBetaRBM 用の Free Energy Hist & 分布比較
    # =====================================================================================
    def pretrain_evaluation_singleRBM(
        rbm: SingleBetaRBM,
        epoch: int,
        train_loader: DataLoader,
        test_loader: DataLoader,
        train_data_counts_map: List[Dict[str, float]],
        test_data_counts_map: List[Dict[str, float]],
        round_list: List[int],
        data_counts_map_all: List[Dict[str, float]],
        dataset: RnaSeqBetaDataset,  # ← 追加（marginal 用）
        out_dir: str,
        device: str,
    ):
        """
        SingleBetaRBM 事前学習エポックごとに呼び出し：
        (1) Free‑Energy ヒスト (train / test / random)
        (2) hist_top_100 … 最終ラウンドのみ
        (3) マージナル分布比較 … 最終ラウンドのみ, ファイル名に single_rbm_ prefix
        """
        # ---------- 1) Free‑energy histogram ----------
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
            out_dir=out_dir,
            bins=50,
        )

        # ---------- 2) hist_top_100  (最終ラウンドのみ) ----------
        r_final = round_list[-1]  # 昇順ソート済み
        b_final = len(round_list) - 1  # beta index

        dist_comp_file = os.path.join(
            out_dir, f"single_rbm_distribution_comparison_epoch_{epoch}.txt"
        )
        print_distribution_comparison_singleBeta(
            rbm=rbm,
            round_list=[r_final],  # ← 最終ラウンドだけ
            data_counts_map=[data_counts_map_all[b_final]],
            train_data_counts_map=[train_data_counts_map[b_final]],
            test_data_counts_map=[test_data_counts_map[b_final]],
            output_file=dist_comp_file,
            samples_per_round=1000,
            device=device,
            top_n=100,
            epoch=epoch,
        )

        # ---------- 3) Marginal 図 (prefix 付き, 最終ラウンドのみ) ----------
        plot_marginal_distribution_comparison_by_round(
            rbm=rbm,
            dataset=dataset,
            round_list=[r_final],  # ← 最終ラウンドだけ
            out_dir=out_dir,
            epoch=epoch,
            device=device,
            num_samples=1000,
            burn_in=50,
            file_prefix="single_rbm_",  # ← prefix を付与
        )

    # -----------------------------
    # 4) SingleBetaRBM 事前学習
    # -----------------------------
    single_rbm = SingleBetaRBM(D, Q, D * hidden_units_factor, reg_lambda=1e-4).to(
        device
    )
    optimizer_pre = optim.Adam(single_rbm.parameters(), lr=1e-2)

    pretrain_epoch_list = []
    pretrain_loss_list_train = []
    pretrain_loss_list_test = []
    pretrain_recon_list_train = []
    pretrain_recon_list_test = []
    pretrain_pl_list_train = []
    pretrain_pl_list_test = []

    def compute_single_rbm_metrics(
        rbm: SingleBetaRBM, loader_subset: DataLoader, device: str, cd_k=1
    ):
        rbm.eval()
        sum_loss_ = 0.0
        sum_recon_ = 0.0
        sum_pl_ = 0.0
        cnt_ = 0
        with torch.no_grad():
            for v_batch, _ in loader_subset:
                B_ = v_batch.size(0)
                cnt_ += B_
                v_batch = v_batch.to(device)
                loss_val_ = single_beta_cd_loss(rbm, v_batch, cd_k=cd_k)
                sum_loss_ += loss_val_.item() * B_
                r_err = reconstruction_error_single(rbm, v_batch)
                sum_recon_ += r_err * B_
                pl_val = compute_pseudo_likelihood_incr_single(rbm, v_batch, True)
                sum_pl_ += pl_val * B_
        if cnt_ == 0:
            return 0.0, 0.0, 0.0
        return (sum_loss_ / cnt_, sum_recon_ / cnt_, sum_pl_ / cnt_)

    print("\n=== [Pre-training SingleBetaRBM] ===")

    def plot_single_rbm_pretrain_history(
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
        SingleBetaRBM 事前学習履歴の可視化。
        - CD Loss         (train / test)
        - Reconstruction  (train / test)
        - -Log PL         (train / test)
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes = axes.flatten()

        # 1) CD Loss
        ax = axes[0]
        ax.plot(
            epoch_list,
            train_loss_list,
            marker="o",
            linestyle="-",
            label="CD Loss (Train)",
        )
        ax.plot(
            epoch_list,
            test_loss_list,
            marker="s",
            linestyle="--",
            label="CD Loss (Test)",
        )
        ax.set_title("SingleRBM CD Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True)
        ax.legend()

        # 2) Reconstruction Error
        ax = axes[1]
        ax.plot(
            epoch_list,
            train_recon_list,
            marker="o",
            linestyle="-",
            label="Recon Err (Train)",
        )
        ax.plot(
            epoch_list,
            test_recon_list,
            marker="s",
            linestyle="--",
            label="Recon Err (Test)",
        )
        ax.set_title("SingleRBM Reconstruction Error")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mismatch Fraction")
        ax.grid(True)
        ax.legend()

        # 3) -Log Pseudo-Likelihood
        ax = axes[2]
        ax.plot(
            epoch_list,
            train_pl_list,
            marker="o",
            linestyle="-",
            label="-Log PL (Train)",
        )
        ax.plot(
            epoch_list, test_pl_list, marker="s", linestyle="--", label="-Log PL (Test)"
        )
        ax.set_title("SingleRBM Pseudo-Likelihood")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("-Log PL (approx)")
        ax.grid(True)
        ax.legend()

        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[INFO] Saved SingleRBM pretrain history => {out_path}")

    for ep in range(epochs_pre):
        single_rbm.train()
        sum_loss = 0.0
        cnt_data = 0
        for v_batch, _ in loader_final_top_train:
            B_ = v_batch.size(0)
            cnt_data += B_
            v_batch = v_batch.to(device)

            optimizer_pre.zero_grad()
            loss_ = single_beta_cd_loss(single_rbm, v_batch, cd_k=cd_k_pre)
            loss_.backward()
            optimizer_pre.step()
            sum_loss += loss_.item() * B_
        avg_loss_train_this = sum_loss / cnt_data if cnt_data > 0 else 0.0

        if (ep % 50 == 0) or (ep == epochs_pre - 1):
            tr_loss, tr_recon, tr_pl = compute_single_rbm_metrics(
                single_rbm, loader_final_top_train, device, cd_k_pre
            )
            te_loss, te_recon, te_pl = compute_single_rbm_metrics(
                single_rbm, loader_final_top_test, device, cd_k_pre
            )

            pretrain_epoch_list.append(ep)
            pretrain_loss_list_train.append(tr_loss)
            pretrain_loss_list_test.append(te_loss)
            pretrain_recon_list_train.append(tr_recon)
            pretrain_recon_list_test.append(te_recon)
            pretrain_pl_list_train.append(tr_pl)
            pretrain_pl_list_test.append(te_pl)
            print(
                f"[Pretrain Ep={ep}/{epochs_pre}] "
                f"lossTrain={tr_loss:.4f}, lossTest={te_loss:.4f}, "
                f"reconTrain={tr_recon:.4f}, reconTest={te_recon:.4f}, "
                f"plTrain={tr_pl:.4f}, plTest={te_pl:.4f}"
            )
            # --- ここで free_energy_hist, roundごとの top100ヒストグラムなど出力 ---
            pretrain_evaluation_singleRBM(
                rbm=single_rbm,
                epoch=ep,
                train_loader=train_loader,
                test_loader=test_loader,
                train_data_counts_map=train_data_counts_map,
                test_data_counts_map=test_data_counts_map,
                round_list=round_list,
                data_counts_map_all=data_counts_map_all,
                dataset=dataset,
                out_dir=output_dir,
                device=device,
            )

            if len(pretrain_epoch_list) > 0:

                pretrain_history_png = os.path.join(
                    output_dir, f"pretrain_curves_ep_{ep}.png"
                )
                plot_single_rbm_pretrain_history(
                    epoch_list=pretrain_epoch_list,
                    train_loss_list=pretrain_loss_list_train,
                    test_loss_list=pretrain_loss_list_test,
                    train_recon_list=pretrain_recon_list_train,
                    test_recon_list=pretrain_recon_list_test,
                    train_pl_list=pretrain_pl_list_train,
                    test_pl_list=pretrain_pl_list_test,
                    out_path=pretrain_history_png,
                )

        else:
            print(
                f"[Pretrain Ep={ep}/{epochs_pre}] lossTrain={avg_loss_train_this:.4f}"
            )
    pretrain_path = os.path.join(output_dir, "pretrained_single_rbm.pth")
    torch.save({"model_state_dict": single_rbm.state_dict()}, pretrain_path)
    print(f"[INFO] saved single_rbm => {pretrain_path}")

    # -----------------------------
    # 5) 多βRBMの構築 + 事前学習重み読み込み
    # -----------------------------
    hidden_units_main = D * hidden_units_factor
    rbm = BetaPottsRBM(
        D=D,
        Q=Q,
        hidden_units=hidden_units_main,
        num_betas=num_betas,
        reg_lambda=reg_lambda,
        beta_reg_lambda=beta_reg_lambda,
        beta_dist_reg_lambda=beta_dist_reg_lambda,
    ).to(device)

    # SingleRBM の重みをコピー (βmax で割る)
    checkpoint_single = torch.load(pretrain_path, map_location=device)
    single_rbm.load_state_dict(checkpoint_single["model_state_dict"])

    with torch.no_grad():
        beta_max = rbm.beta_schedule().detach().cpu().numpy()[-1]
        rbm.W.copy_(single_rbm.W / beta_max)
        rbm.b_v.copy_(single_rbm.b_v / beta_max)
        rbm.b_h.copy_(single_rbm.b_h / beta_max)
    print("[INFO] Copied W, b_v, b_h from SingleBetaRBM to BetaPottsRBM")

    # optimizer セットアップ
    param_groups = [{"params": [rbm.W, rbm.b_v, rbm.b_h], "lr": lr_main}]
    if rbm.beta_schedule.diff_params is not None:
        param_groups.append({"params": rbm.beta_schedule.diff_params, "lr": lr_beta})

    optimizer = optim.Adam(param_groups)
    steps_per_epoch = len(train_loader)
    total_steps_main = steps_per_epoch * epochs_main
    scheduler = OneCycleLR(
        optimizer,
        max_lr=(
            [lr_main, lr_beta] if rbm.beta_schedule.diff_params is not None else lr_main
        ),
        total_steps=total_steps_main,
        pct_start=pct_start,
        anneal_strategy="cos",
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )

    start_epoch = 0
    if resume:
        ckpt_files = glob.glob(ckpt_pattern)
        if len(ckpt_files) > 0:
            epochs_found = []
            for cf in ckpt_files:
                m_ = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(cf))
                if m_:
                    ep_num = int(m_.group(1))
                    epochs_found.append((ep_num, cf))
            if len(epochs_found) > 0:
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

    round_recon_history_train = defaultdict(dict)
    round_recon_history_test = defaultdict(dict)
    round_pl_history_train = defaultdict(dict)
    round_pl_history_test = defaultdict(dict)

    distribution_metrics_history = {}
    betas_history = []
    params_history = []
    round_recon_history = defaultdict(dict)
    round_pl_history = defaultdict(dict)
    epoch_time_list = []
    step_time_list = []
    mem_alloc_list = []
    mem_reserved_list = []

    # pCD のチェーンバッファ
    persistent_buffers = None
    if use_pcd:
        chain_count = batch_size
        persistent_buffers = []
        for _ in range(num_betas):
            cats_2d = torch.randint(0, Q, (chain_count, D), device=device)
            one_hot_init = F.one_hot(cats_2d, num_classes=Q).float()
            one_hot_init = one_hot_init.view(chain_count, D * Q)
            persistent_buffers.append(one_hot_init)

    # round毎に再構成誤差/PLを計算
    # def compute_round_wise_recon_and_pl(rbm_model, ds, round_idx_list, device, cd_steps=1, batch_size=512, train_or_test="train"):
    #     recon_dict = {}
    #     pl_dict = {}
    #     rbm_model.eval()
    #     for r_ in round_idx_list:
    #         local_idx = []
    #         for i in ds:
    #             oh_, bidx_, rc_, seq_ = dataset.get_full_record(i)
    #             if bidx_ == r_:
    #                 local_idx.append(i)
    #         if not local_idx:
    #             recon_dict[r_] = None
    #             pl_dict[r_] = None
    #             continue
    #         subset_ds = Subset(dataset, local_idx)
    #         loader_sub = DataLoader(subset_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    #         sum_recon, cnt_recon = 0.0, 0
    #         sum_pl, cnt_pl = 0.0, 0
    #         with torch.no_grad():
    #             for v_b, bidx_b in loader_sub:
    #                 B_ = v_b.size(0)
    #                 v_b = v_b.to(device)
    #                 bidx_b = bidx_b.to(device)
    #                 # recon
    #                 err_ = reconstruction_error(rbm_model, v_b, bidx_b)
    #                 sum_recon += err_*B_
    #                 cnt_recon += B_
    #                 # PL
    #                 pl_ = compute_pseudo_likelihood_incr(rbm_model, v_b, bidx_b, single_random_site=True)
    #                 sum_pl += pl_*B_
    #                 cnt_pl += B_
    #         recon_dict[r_] = sum_recon/cnt_recon if cnt_recon>0 else None
    #         pl_dict[r_] = sum_pl/cnt_pl if cnt_pl>0 else None
    #     return recon_dict, pl_dict
    # -----------------------------
    # 6) 本学習ループ (BetaPottsRBM)
    # -----------------------------
    print("\n=== [Main Training BetaPottsRBM] ===")
    for ep in range(start_epoch, epochs_main):
        print(f"\n== [Epoch {ep}/{epochs_main}] ==")
        start_time = time.time()
        rbm.train()
        sum_loss_ep = 0.0
        count_train_ep = 0
        step_count = 0
        step_sum_time = 0.0

        for v_batch, bidx_batch in train_loader:
            step_start = time.time()
            B_ = v_batch.size(0)
            count_train_ep += B_
            v_batch = v_batch.to(device)
            bidx_batch = bidx_batch.to(device)

            optimizer.zero_grad()

            if use_pcd:
                total_batch_loss = 0.0
                unique_betas = bidx_batch.unique()
                for b_ in unique_betas:
                    mask_ = bidx_batch == b_
                    v_sub = v_batch[mask_]
                    size_sub = v_sub.size(0)
                    buf = persistent_buffers[b_][:size_sub]
                    for _ in range(cd_steps_main):
                        buf, _ = rbm(
                            buf,
                            torch.full(
                                (size_sub,), b_, device=device, dtype=torch.long
                            ),
                        )
                    persistent_buffers[b_][:size_sub] = buf
                    neg_samples = buf
                    neg_bidx = torch.full(
                        (size_sub,), b_, device=device, dtype=torch.long
                    )

                    loss_val_sub, _, _ = compute_loss(
                        rbm,
                        v_sub,
                        torch.full((size_sub,), b_, device=device, dtype=torch.long),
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

        epoch_time = time.time() - start_time
        epoch_time_list.append(epoch_time)
        epoch_list.append(ep)
        if step_count > 0:
            step_time_list.append(step_sum_time / step_count * 1000.0)
        else:
            step_time_list.append(0.0)

        if device != "cpu":
            alloc = torch.cuda.memory_allocated(device) / 1024**2
            reserved = torch.cuda.memory_reserved(device) / 1024**2
            mem_alloc_list.append(alloc)
            mem_reserved_list.append(reserved)
        else:
            mem_alloc_list.append(0.0)
            mem_reserved_list.append(0.0)

        # 50epoch単位 + 最終 で評価
        if (ep % 50 == 0) or (ep == epochs_main - 1):
            epoch_list_for_plot.append(ep)
            avg_train_loss = sum_loss_ep / count_train_ep if count_train_ep > 0 else 0.0

            rbm.eval()
            # test loss
            sum_test_loss_ = 0.0
            sum_test_count_ = 0
            with torch.no_grad():
                for v_batch, bidx_batch in test_loader:
                    Bval = v_batch.size(0)
                    v_batch = v_batch.to(device)
                    bidx_batch = bidx_batch.to(device)
                    sum_test_count_ += Bval
                    vneg = v_batch.clone()
                    for _ in range(cd_steps_main):
                        vneg, _ = rbm(vneg, bidx_batch)
                    l_val, _, _ = compute_loss(
                        rbm, v_batch, bidx_batch, vneg, bidx_batch
                    )
                    sum_test_loss_ += l_val.item() * Bval
            avg_test_loss = (
                sum_test_loss_ / sum_test_count_ if sum_test_count_ > 0 else 0.0
            )

            # train recon
            sum_recon_train = 0.0
            cnt_recon_train = 0
            with torch.no_grad():
                for v_batch, bidx_batch in train_loader:
                    Btr = v_batch.size(0)
                    v_batch = v_batch.to(device)
                    bidx_batch = bidx_batch.to(device)
                    err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                    sum_recon_train += err_ * Btr
                    cnt_recon_train += Btr
            avg_recon_train = (
                sum_recon_train / cnt_recon_train if cnt_recon_train > 0 else 0.0
            )

            # test recon
            sum_recon_test = 0.0
            cnt_recon_test = 0
            with torch.no_grad():
                for v_batch, bidx_batch in test_loader:
                    Bv_ = v_batch.size(0)
                    v_batch = v_batch.to(device)
                    bidx_batch = bidx_batch.to(device)
                    err_ = reconstruction_error(rbm, v_batch, bidx_batch)
                    sum_recon_test += err_ * Bv_
                    cnt_recon_test += Bv_
            avg_recon_test = (
                sum_recon_test / cnt_recon_test if cnt_recon_test > 0 else 0.0
            )
            round_to_idx = dataset.round_to_idx

            # # train pseudo-likelihood
            # train_subset_loader = random_subset_of_dataloader(train_loader, max_subset_size=1000)
            # sum_pl_train=0.0
            # cnt_pl_train=0
            # with torch.no_grad():
            #     for v_batch, bidx_batch in train_subset_loader:
            #         B_ = v_batch.size(0)
            #         v_batch = v_batch.to(device)
            #         bidx_batch = bidx_batch.to(device)
            #         pl_ = compute_pseudo_likelihood_incr(rbm, v_batch, bidx_batch, single_random_site=True)
            #         sum_pl_train += pl_*B_
            #         cnt_pl_train += B_
            # avg_pl_train = sum_pl_train/cnt_pl_train if cnt_pl_train>0 else 0.0
            #
            # # test pseudo-likelihood
            # test_subset_loader = random_subset_of_dataloader(test_loader, max_subset_size=1000)
            # sum_pl_test=0.0
            # cnt_pl_test=0
            # with torch.no_grad():
            #     for v_batch, bidx_batch in test_subset_loader:
            #         B_ = v_batch.size(0)
            #         v_batch = v_batch.to(device)
            #         bidx_batch = bidx_batch.to(device)
            #         pl_ = compute_pseudo_likelihood_incr(rbm, v_batch, bidx_batch, single_random_site=True)
            #         sum_pl_test += pl_*B_
            #         cnt_pl_test += B_
            # avg_pl_test = sum_pl_test/cnt_pl_test if cnt_pl_test>0 else 0.0

            train_loss_list.append(avg_train_loss)
            test_loss_list.append(avg_test_loss)
            train_recon_list.append(avg_recon_train)
            test_recon_list.append(avg_recon_test)
            # train_pl_list.append(avg_pl_train)
            # test_pl_list.append(avg_pl_test)

            # round-wise
            recon_dict_tr, pl_dict_tr = compute_round_wise_recon_and_pl(
                rbm,
                dataset,
                train_indices,
                device,
                round_list,
                cd_steps=cd_steps_main,
                random_site=True,
                batch_size=batch_size,
            )
            recon_dict_te, pl_dict_te = compute_round_wise_recon_and_pl(
                rbm,
                dataset,
                test_indices,
                device,
                round_list,
                cd_steps=cd_steps_main,
                random_site=True,
                batch_size=batch_size,
            )

            round_recon_history_train[ep] = recon_dict_tr
            round_recon_history_test[ep] = recon_dict_te
            round_pl_history_train[ep] = pl_dict_tr
            round_pl_history_test[ep] = pl_dict_te

            # 「ラウンドごとのPL」 => 重み付き平均
            # w_i = round_weight_train[i] など
            # pl_i = pl_dict_tr[i], i は round_idx
            sum_w_train = 0.0
            sum_val_train = 0.0
            sum_w_test = 0.0
            sum_val_test = 0.0
            for r_idx in range(num_betas):
                idx = dataset.rounds_sorted[r_idx]
                pl_tr_i = pl_dict_tr.get(idx, None)
                if (pl_tr_i is not None) and (round_weight_train[r_idx] > 0):
                    sum_w_train += round_weight_train[r_idx]
                    sum_val_train += round_weight_train[r_idx] * pl_tr_i
                pl_te_i = pl_dict_te.get(idx, None)
                if (pl_te_i is not None) and (round_weight_test[r_idx] > 0):
                    sum_w_test += round_weight_test[r_idx]
                    sum_val_test += round_weight_test[r_idx] * pl_te_i
            if sum_w_train > 0:
                overall_pl_train = sum_val_train / sum_w_train
            else:
                overall_pl_train = 0.0
            if sum_w_test > 0:
                overall_pl_test = sum_val_test / sum_w_test
            else:
                overall_pl_test = 0.0
            train_pl_list.append(overall_pl_train)
            test_pl_list.append(overall_pl_test)

            print(
                f" [Eval@Epoch {ep}] "
                f"train_loss={avg_train_loss:.4f}, test_loss={avg_test_loss:.4f}, "
                f"train_recon={avg_recon_train:.4f}, test_recon={avg_recon_test:.4f}, "
                f"train_pl={overall_pl_train:.4f}, test_pl={overall_pl_test:.4f}"
            )

            # checkpoint
            ckpt_path = os.path.join(output_dir, f"checkpoint_epoch_{ep}.pth")
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": rbm.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                ckpt_path,
            )

            # 分布比較
            dist_comp_file = os.path.join(
                output_dir, f"distribution_comparison_epoch_{ep}.txt"
            )
            metrics_by_round = print_distribution_comparison(
                rbm=rbm,
                data_counts_map=data_counts_map_all,
                round_list=round_list,
                output_file=dist_comp_file,
                samples_per_round=1000,
                device=device,
                top_n=100,
                epoch=ep,
                train_data_counts_map=train_data_counts_map,
                test_data_counts_map=test_data_counts_map,
            )
            distribution_metrics_history[ep] = metrics_by_round

            # フリーエネルギー ヒスト
            train_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                rbm, train_loader, device, max_samples_per_beta=1000
            )
            test_energies_by_beta = compute_free_energy_for_loader_by_beta_subset(
                rbm, test_loader, device, max_samples_per_beta=1000
            )
            random_energies_by_beta = {}
            for bidx_ in range(num_betas):
                n_rand = 1000
                random_energies_by_beta[bidx_] = (
                    compute_free_energy_for_random_data_by_beta(
                        rbm, n_rand, D, Q, bidx_, device
                    )
                )
            plot_free_energy_histogram_by_beta(
                train_energies_by_beta,
                test_energies_by_beta,
                random_energies_by_beta,
                epoch=ep,
                out_dir=output_dir,
                bins=50,
            )

            # 学習履歴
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

            # 分布メトリクス履歴
            dist_metrics_fig = os.path.join(
                output_dir, f"distribution_metrics_history_epoch_{ep}.png"
            )
            plot_distribution_metrics_history(
                distribution_metrics_history, round_list, dist_metrics_fig
            )

            # Beta履歴・パラメータ統計
            cur_betas = rbm.beta_schedule().detach().cpu().numpy()
            betas_history.append((ep, cur_betas))
            w_mean = rbm.W.data.abs().mean().item()
            bv_mean = rbm.b_v.data.abs().mean().item()
            bh_mean = rbm.b_h.data.abs().mean().item()
            params_history.append((ep, w_mean, bv_mean, bh_mean))

            plot_beta_history(betas_history, output_dir, ep)
            plot_rbm_params_stats(params_history, output_dir, ep)

            # round-wise metrics
            round_metrics_fig = os.path.join(
                output_dir, f"round_wise_metrics_history_epoch_{ep}.png"
            )
            # plot_round_wise_metrics_history(round_list, round_recon_history, round_pl_history, round_metrics_fig)
            plot_round_wise_metrics_history(
                round_list,
                round_recon_history_train,
                round_recon_history_test,
                round_pl_history_train,
                round_pl_history_test,
                round_metrics_fig,
            )
            # マージナル可視化
            plot_marginal_distribution_comparison_by_round(
                rbm=rbm,
                dataset=dataset,
                round_list=round_list,
                out_dir=output_dir,
                epoch=ep,
                device=device,
                num_samples=1000,
                burn_in=50,
            )
        else:
            avg_train_loss = sum_loss_ep / count_train_ep if count_train_ep > 0 else 0.0
            print(
                f" (epoch={ep}) train_loss={avg_train_loss:.4f} [no test evaluation now]"
            )

    final_betas = rbm.beta_schedule().detach().cpu().numpy()
    print("\n=== Learned Beta values ===")
    for i, r_ in enumerate(round_list):
        print(f"  round={r_} -> beta_idx={i}, Beta={final_betas[i]:.4f}")

    time_mem_fig = os.path.join(output_dir, f"time_memory_usage.png")
    plot_timing_memory_history(
        epoch_list=epoch_list,
        epoch_time_list=epoch_time_list,
        step_time_list=step_time_list,
        mem_alloc_list=mem_alloc_list,
        mem_reserved_list=mem_reserved_list,
        out_path=time_mem_fig,
    )

    print("[Done]")


if __name__ == "__main__":
    # プリトレーニングと本トレーニングを通して実行
    # resume=Falseで最初から
    main(resume=False)
