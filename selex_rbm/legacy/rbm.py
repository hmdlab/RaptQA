from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


# --------------------------------------------------
# One-Hot <-> Potts utility
# --------------------------------------------------
def one_hot_encoding(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    labels: shape=(B,) ∈ [0..num_classes-1]
    return: shape=(B, num_classes) の One-Hot
    """
    bsize = labels.size(0)
    out = torch.zeros(bsize, num_classes, device=labels.device)
    out[torch.arange(bsize), labels] = 1.0
    return out


def potts_to_onehot(batch: torch.Tensor, D: int, Q: int) -> torch.Tensor:
    """
    batch: shape=(B, D), 各成分 ∈[0..Q-1]
    => return shape=(B, D*Q) の one-hot
    """
    bsize = batch.size(0)
    out_list = []
    for d in range(D):
        cat_ids = batch[:, d]  # (B,)
        oh = one_hot_encoding(cat_ids, Q)  # (B,Q)
        out_list.append(oh)
    return torch.cat(out_list, dim=1)  # (B, D*Q)


def onehot_to_potts(v: torch.Tensor, D: int, Q: int) -> torch.Tensor:
    """
    v: shape=(B, D*Q) の One-Hot
    => return: shape=(B, D), 各成分 ∈[0..Q-1]
    """
    bsize = v.size(0)
    out = []
    for d in range(D):
        start = d * Q
        end = start + Q
        slice_ = v[:, start:end]  # (B, Q)
        cat = torch.argmax(slice_, dim=1)  # (B,)
        out.append(cat)
    return torch.stack(out, dim=1)  # (B, D)


# --------------------------------------------------
# テストデータ生成用: Potts可視 + Bernoulli隠れ
# --------------------------------------------------
class TestDataPottsRBM:
    """
    可視層: (D,Q) => D*Q dimension (one-hot)
    隠れ層: Bernoulli
    一定のランダムパラメータからデータ生成を行うクラス
    """

    def __init__(self, D: int, Q: int, hidden_units: int, seed=123):
        torch.manual_seed(seed)
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.visible_dim = D * Q

        scale = 1.0
        # shape=(D,Q,hidden_units)
        self.W = torch.randn(D, Q, hidden_units) * scale
        # b_v: (D,Q)
        self.b_v = torch.zeros(D, Q)
        # b_h: (hidden_units,)
        self.b_h = torch.zeros(hidden_units)

    def to_device(self, device="cpu"):
        self.W = self.W.to(device)
        self.b_v = self.b_v.to(device)
        self.b_h = self.b_h.to(device)

    @torch.no_grad()
    def sample_h(self, v: torch.Tensor, beta: float) -> torch.Tensor:
        """
        v: shape=(B, D,Q) one-hot
        logits_h[j] = beta*( Σ_{i,k} W[i,k,j]*v[i,k ] + b_h[j] )
        => Bernoulliサンプル
        """
        linear = torch.einsum("bdq,dqh->bh", v, self.W) + self.b_h
        linear = linear * beta
        p_h = torch.sigmoid(linear)
        return torch.bernoulli(p_h)

    @torch.no_grad()
    def sample_v(self, h: torch.Tensor, beta: float) -> torch.Tensor:
        """
        p(v_{i,k}=1 | h) = softmax across k of [ beta*( b_v[i,k] + Σ_j W[i,k,j]*h_j ) ]
        => カテゴリ抽選
        """
        B = h.size(0)
        linear_v = torch.einsum("bh,dqh->bdq", h, self.W) + self.b_v
        linear_v = linear_v * beta

        out = []
        for d in range(self.D):
            logits_d = linear_v[:, d, :]  # (B, Q)
            probs_d = F.softmax(logits_d, dim=1)
            cat_ids = torch.multinomial(probs_d, 1)  # (B,1)
            oh = torch.zeros_like(probs_d).scatter_(1, cat_ids, 1.0)
            out.append(oh)
        return torch.stack(out, dim=1)  # (B,D,Q)

    @torch.no_grad()
    def gibbs_sampling(
        self, v_init: torch.Tensor, beta: float, steps=1
    ) -> torch.Tensor:
        v = v_init.clone()
        for _ in range(steps):
            h = self.sample_h(v, beta)
            v = self.sample_v(h, beta)
        return v

    @torch.no_grad()
    def generate_samples(
        self, beta: float, num_samples: int, burn_in=100
    ) -> torch.Tensor:
        """
        返: shape=(num_samples, D,Q) one-hot
        """
        device = self.W.device
        v_init = torch.zeros(num_samples, self.D, self.Q, device=device)
        # 一様ランダム初期化
        for i in range(self.D):
            cats = torch.randint(self.Q, size=(num_samples,), device=device)
            v_init[torch.arange(num_samples), i, cats] = 1.0

        # burn-in
        v_burned = self.gibbs_sampling(v_init, beta, steps=burn_in)
        return v_burned

    def get_params(self):
        return {
            "W": self.W.detach().cpu().clone(),
            "b_v": self.b_v.detach().cpu().clone(),
            "b_h": self.b_h.detach().cpu().clone(),
        }


# --------------------------------------------------
# データセット: 複数βで各サンプルを生成 (v, beta_idx)
# --------------------------------------------------
class GeneratedBetaDataset(Dataset):
    """
    (v, beta_idx) のペアを持つ
      v: shape=(D*Q,)  (one-hotフラット)
      beta_idx: int
    """

    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units_test: int,
        betas_list: List[float],
        each_samples=2000,
        device="cpu",
    ):
        super().__init__()
        self.D = D
        self.Q = Q
        self.betas_list = betas_list
        self.num_betas = len(betas_list)
        self.each_samples = each_samples
        self.total_samples = each_samples * self.num_betas

        self.rbm_test = TestDataPottsRBM(D, Q, hidden_units_test, seed=999)
        self.rbm_test.to_device(device)

        data_list = []
        bidx_list = []
        for i, bval in enumerate(betas_list):
            # (each_samples, D,Q)
            v_samps_3d = self.rbm_test.generate_samples(bval, each_samples, burn_in=200)
            # flatten
            v_samps = v_samps_3d.view(each_samples, D * Q)
            data_list.append(v_samps)
            bidx_list.append(
                torch.full((each_samples,), i, dtype=torch.long, device=device)
            )

        self.data = torch.cat(data_list, dim=0)  # (N, D*Q)
        self.beta_indices = torch.cat(bidx_list, dim=0)  # (N,)

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        return self.data[idx], self.beta_indices[idx]

    def get_betas(self):
        return self.betas_list

    def get_test_rbm_params(self):
        return self.rbm_test.get_params()

    def get_raw_data(self):
        return self.data, self.beta_indices


# --------------------------------------------------
# BetaSchedule: β_0=1.0固定, 差分をsoftplus累積
# --------------------------------------------------
class BetaSchedule(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        if K > 1:
            self.diff_params = nn.Parameter(torch.zeros(K - 1))
        else:
            self.diff_params = None

    def forward(self) -> torch.Tensor:
        if self.K == 1:
            return torch.tensor([1.0], device=self.diff_params.device)
        betas = [torch.tensor(1.0, device=self.diff_params.device)]
        for i in range(self.K - 1):
            new_beta = betas[-1] + F.softplus(self.diff_params[i])
            betas.append(new_beta)
        return torch.stack(betas)


# --------------------------------------------------
# 学習RBM (W shape=(D,Q,hidden_units)) + L^2_1 regularization
# --------------------------------------------------
class BetaPottsRBM(nn.Module):
    """
    - W: (D,Q,hidden)
    - b_v: (D,Q)
    - b_h: (hidden,)
    - L^2_1 正則化 => sum_j( sum_{i,k} |W[i,k,j]| )^2
    """

    def __init__(
        self, D: int, Q: int, hidden_units: int, num_betas: int, reg_lambda=0.0
    ):
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.reg_lambda = reg_lambda

        scale = 0.01
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(torch.zeros(hidden_units))

        self.beta_schedule = BetaSchedule(num_betas)

    def sample_h(self, v: torch.Tensor, beta_idx: torch.Tensor):
        """
        p(h_j=1|v) = sigmoid( beta * [Σ_{i,k} W[i,k,j]*v_{i,k} + b_h[j]] )
        """
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]  # shape=(B,)

        linear = torch.einsum("bdq,dqh->bh", v_3d, self.W) + self.b_h
        linear = linear * betas_for_batch.unsqueeze(1)
        p_h = torch.sigmoid(linear)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor, beta_idx: torch.Tensor):
        """
        p(v_{i,k}=1|h) = softmax_{k}( beta*( b_v[i,k] + Σ_j W[i,k,j]*h_j ) )
        返: v: (B, D*Q), p_v: (B, D*Q)
        """
        B = h.size(0)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]

        linear_v = torch.einsum("bh,dqh->bdq", h, self.W) + self.b_v
        linear_v = linear_v * betas_for_batch.unsqueeze(1).unsqueeze(2)

        v_list = []
        p_list = []
        for d in range(self.D):
            logits_d = linear_v[:, d, :]  # (B, Q)
            probs_d = F.softmax(logits_d, dim=1)
            cat_ids = torch.multinomial(probs_d, 1)  # (B,1)
            oh = torch.zeros_like(probs_d).scatter_(1, cat_ids, 1.0)
            v_list.append(oh)
            p_list.append(probs_d)
        v_out = torch.stack(v_list, dim=1)  # (B,D,Q)
        p_out = torch.stack(p_list, dim=1)  # (B,D,Q)

        return v_out.view(B, self.D * self.Q), p_out.view(B, self.D * self.Q)

    def forward(self, v: torch.Tensor, beta_idx: torch.Tensor):
        """
        1-step Gibbs
        """
        h, p_h = self.sample_h(v, beta_idx)
        v_recon, p_v_recon = self.sample_v(h, beta_idx)
        return v_recon, p_v_recon

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        """
        F(v) = - [ beta* ( Σ_{i,k} b_v[i,k]*v_{i,k} ) + Σ_j softplus( beta*(Σ_{i,k}W[i,k,j]*v_{i,k}+ b_h[j]) ) ]
        """
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]

        vbias_term = (v_3d * self.b_v).sum(dim=(1, 2))  # (B,)
        vbias_term = vbias_term * betas_for_batch

        linear = torch.einsum("bdq,dqh->bh", v_3d, self.W) + self.b_h
        linear = linear * betas_for_batch.unsqueeze(1)
        hidden_term = F.softplus(linear).sum(dim=1)
        return -(vbias_term + hidden_term)

    def free_energy_mean(self, v: torch.Tensor, bidx: torch.Tensor):
        """バッチ平均で返す"""
        return self.free_energy(v, bidx).mean()

    def l2_1_regularization(self):
        """
        L^2_1 = sum_j( sum_{i,k} |W[i,k,j]| )^2
        """
        if self.reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        reg_val = 0.0
        for j in range(self.hidden_units):
            group_l1 = self.W[:, :, j].abs().sum()
            reg_val += group_l1**2
        return 0.5 * self.reg_lambda * reg_val

    def regularization_loss(self):
        return self.l2_1_regularization()


# --------------------------------------------------
# CD & PCD
# --------------------------------------------------
def cd_k_sampling(rbm: BetaPottsRBM, v0: torch.Tensor, bidx: torch.Tensor, k: int):
    """
    通常CD-k: ミニバッチ v0 からk-step Gibbs
    """
    vk = v0.clone()
    for _ in range(k):
        vk, _ = rbm(vk, bidx)
    return vk


def compute_loss(
    rbm: BetaPottsRBM,
    v0: torch.Tensor,
    bidx0: torch.Tensor,
    vk: torch.Tensor,
    bidxk: torch.Tensor,
):
    """
    CD損失: F(v0)-F(vk) + regularization
    """
    F0 = rbm.free_energy_mean(v0, bidx0)
    Fk = rbm.free_energy_mean(vk, bidxk)
    cd_loss = F0 - Fk
    reg_loss = rbm.regularization_loss()
    total_loss = cd_loss + reg_loss
    return total_loss, F0.detach(), Fk.detach()


# --------------------------------------------------
# 再構成誤差 (サイトレベルでのミスマッチ率)
# --------------------------------------------------
def reconstruction_error(
    rbm: BetaPottsRBM, v_batch: torch.Tensor, bidx_batch: torch.Tensor
) -> float:
    """
    1-step再構成: v -> h -> v_recon
    サイト単位でのミスマッチ率を算出
      - mismatch_fraction = (#mismatch_sites) / (B*D)
      - range=[0,1]
    """
    rbm.eval()
    with torch.no_grad():
        h, _ = rbm.sample_h(v_batch, bidx_batch)
        v_recon, _ = rbm.sample_v(h, bidx_batch)
        label_orig = onehot_to_potts(v_batch, rbm.D, rbm.Q)  # (B,D)
        label_recon = onehot_to_potts(v_recon, rbm.D, rbm.Q)  # (B,D)
        # ミスマッチサイト数
        mismatches = (label_orig != label_recon).sum()
        mismatch_fraction = mismatches.float() / (v_batch.size(0) * rbm.D)
    return mismatch_fraction.item()


# --------------------------------------------------
# メイン
# --------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------
    # (A) Dataset 生成
    # --------------------------
    D, Q = 40, 4  # 例: D=2可視サイト x 各Q=3状態 => visible_dim=6
    hidden_units_test = 6
    betas_list = [1.0, 1.5, 2.0]
    each_samples = 20000

    dataset = GeneratedBetaDataset(
        D, Q, hidden_units_test, betas_list, each_samples, device=device
    )
    data_full, bidx_full = dataset.get_raw_data()
    print("Dataset size =", len(dataset))

    gen_params = dataset.get_test_rbm_params()
    print("\n[ DataGenerator RBM Params ]")
    print("  W:\n", gen_params["W"])
    print("  b_v:\n", gen_params["b_v"])
    print("  b_h:\n", gen_params["b_h"])

    # --------------------------
    # (B) 学習モデル
    # --------------------------
    hidden_units_learn = 80
    rbm = BetaPottsRBM(
        D, Q, hidden_units_learn, num_betas=len(betas_list), reg_lambda=1e-2
    ).to(device)

    # --------------------------
    # (C) DataLoader作成 (Train / Val)
    #     - まず "βごと" に分割
    #     - さらに各βデータを 90:10 に random_split
    # --------------------------
    batch_size = 1024
    use_pcd = True
    cd_steps = 5
    epochs = 100

    # βごとに該当データを集める
    data_by_beta = [[] for _ in range(len(betas_list))]
    for i in range(len(dataset)):
        v, bidx = dataset[i]
        data_by_beta[bidx].append(v)

    # 各βについて Dataset化 → 90:10でtrain/val → DataLoader
    train_loaders = []
    val_loaders = []
    for beta_idx, arr in enumerate(data_by_beta):
        arr_t = torch.stack(arr, dim=0)  # (N_i, D*Q)
        ds_all = TensorDataset(arr_t)

        # split 90:10
        total_i = len(ds_all)
        train_i = int(0.9 * total_i)
        val_i = total_i - train_i

        ds_train_i, ds_val_i = random_split(
            ds_all, [train_i, val_i], generator=torch.Generator().manual_seed(42)
        )

        ld_train_i = DataLoader(
            ds_train_i, batch_size=batch_size, shuffle=True, drop_last=True
        )
        ld_val_i = DataLoader(
            ds_val_i, batch_size=batch_size, shuffle=False, drop_last=False
        )

        train_loaders.append(ld_train_i)
        val_loaders.append(ld_val_i)

    # (1) PCD用 => βごとにチェーンバッファを持つ
    chain_count = batch_size
    if use_pcd:
        persistent_buffer = torch.zeros(
            len(betas_list), chain_count, D * Q, device=device
        )
        # ランダム初期化
        for i in range(len(betas_list)):
            for c in range(chain_count):
                for d in range(D):
                    cat = torch.randint(Q, (1,), device=device)
                    persistent_buffer[i, c, d * Q + cat] = 1.0

    optimizer = optim.Adam(rbm.parameters(), lr=1e-2)

    # --------------------------
    # (D) 学習ループ
    # --------------------------
    train_loss_history = []
    val_loss_history = []
    train_recon_history = []
    val_recon_history = []

    print(f"\n=== Training Start (use_pcd={use_pcd}, cd_steps={cd_steps}) ===")
    for ep in range(epochs):
        rbm.train()
        total_loss_sum = 0.0
        total_train_samples = 0

        # --- 訓練 ---
        for beta_idx, loader_i in enumerate(train_loaders):
            for (v_batch,) in loader_i:
                B = v_batch.size(0)
                total_train_samples += B
                v_batch = v_batch.to(device)
                bidx_batch = torch.full((B,), beta_idx, dtype=torch.long, device=device)

                optimizer.zero_grad()

                if use_pcd:
                    # βごとの persistent_buffer から先頭B個をCD-k
                    neg_chains = persistent_buffer[beta_idx, :B].clone()
                    for _ in range(cd_steps):
                        neg_chains, _ = rbm(neg_chains, bidx_batch)
                    persistent_buffer[beta_idx, :B] = neg_chains
                    vk = neg_chains
                    bidx_neg = bidx_batch
                else:
                    # 通常CD
                    vk = cd_k_sampling(rbm, v_batch, bidx_batch, cd_steps)
                    bidx_neg = bidx_batch

                total_loss, _, _ = compute_loss(rbm, v_batch, bidx_batch, vk, bidx_neg)
                total_loss.backward()
                optimizer.step()

                total_loss_sum += total_loss.item() * B

        avg_train_loss = total_loss_sum / total_train_samples

        # --- バリデーション ---
        rbm.eval()
        total_loss_val_sum = 0.0
        total_val_samples = 0
        with torch.no_grad():
            for beta_idx, loader_i in enumerate(val_loaders):
                for (v_batch,) in loader_i:
                    B = v_batch.size(0)
                    total_val_samples += B
                    v_batch = v_batch.to(device)
                    bidx_batch = torch.full(
                        (B,), beta_idx, dtype=torch.long, device=device
                    )

                    # ValidationのCD-k => パラメータ更新はしない
                    vk_val = cd_k_sampling(rbm, v_batch, bidx_batch, cd_steps)
                    val_loss, _, _ = compute_loss(
                        rbm, v_batch, bidx_batch, vk_val, bidx_batch
                    )
                    total_loss_val_sum += val_loss.item() * B

        avg_val_loss = total_loss_val_sum / total_val_samples

        # --- 再構成誤差 (Train) ---
        rbm.eval()
        total_recon_train = 0.0
        total_train_samp2 = 0
        with torch.no_grad():
            for beta_idx, loader_i in enumerate(train_loaders):
                for (v_batch,) in loader_i:
                    B = v_batch.size(0)
                    total_train_samp2 += B
                    v_batch = v_batch.to(device)
                    bidx_batch = torch.full(
                        (B,), beta_idx, dtype=torch.long, device=device
                    )
                    err_rate = reconstruction_error(rbm, v_batch, bidx_batch)
                    total_recon_train += err_rate * B
        avg_train_recon = total_recon_train / total_train_samp2

        # --- 再構成誤差 (Val) ---
        total_recon_val = 0.0
        total_val_samp2 = 0
        with torch.no_grad():
            for beta_idx, loader_i in enumerate(val_loaders):
                for (v_batch,) in loader_i:
                    B = v_batch.size(0)
                    total_val_samp2 += B
                    v_batch = v_batch.to(device)
                    bidx_batch = torch.full(
                        (B,), beta_idx, dtype=torch.long, device=device
                    )
                    err_rate = reconstruction_error(rbm, v_batch, bidx_batch)
                    total_recon_val += err_rate * B
        avg_val_recon = total_recon_val / total_val_samp2

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        train_recon_history.append(avg_train_recon)
        val_recon_history.append(avg_val_recon)

        print(
            f"Epoch [{ep+1}/{epochs}] "
            + f"train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, "
            + f"train_recon={avg_train_recon:.4f}, val_recon={avg_val_recon:.4f}"
        )

    # --------------------------
    # (E) 学習推移の可視化
    # --------------------------
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_history, label="Train Loss")
    plt.plot(val_loss_history, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CD Loss vs Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_recon_history, label="Train Recon Error")
    plt.plot(val_recon_history, label="Val Recon Error")
    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction Error")
    plt.title("Reconstruction Error vs Epoch")
    plt.legend()

    plt.tight_layout()
    plt.show()

    # ---------------------------
    # (F) 学習前 vs 学習後 分布比較 (上位Nパターンを割合で表示)
    # ---------------------------
    def sample_from_learned_rbm(
        rbm: BetaPottsRBM, beta_idx: int, num_samples: int = 2000, burn_in: int = 50
    ):
        device = rbm.W.device
        init_list = []
        for _ in range(rbm.D):
            cat_ids = torch.randint(0, rbm.Q, (num_samples,), device=device)
            oh = torch.zeros(num_samples, rbm.Q, device=device)
            oh[torch.arange(num_samples), cat_ids] = 1.0
            init_list.append(oh)
        v_init = torch.stack(init_list, dim=1)  # (num_samples, D, Q)

        bidx = torch.full((num_samples,), beta_idx, dtype=torch.long, device=device)
        v_burned = v_init
        for _ in range(burn_in):
            v_burned, _ = rbm(v_burned.view(num_samples, -1), bidx)
            v_burned = v_burned.view(num_samples, rbm.D, rbm.Q)
        return v_burned.cpu()

    def count_potts_patterns(
        v: torch.Tensor, num_variables: int, num_states: int
    ) -> Dict[Tuple[int, ...], int]:
        potts_label = onehot_to_potts(v.view(v.size(0), -1), num_variables, num_states)
        out_dict = {}
        for row in potts_label:
            key = tuple(row.tolist())
            out_dict[key] = out_dict.get(key, 0) + 1
        return out_dict

    def print_top_n_patterns_percentage(count_data: dict, count_model: dict, top_n=10):
        """
        - データ側でカウントが多いパターンを上位N個抽出
        - データ合計/モデル合計 で割って割合(%)を表示
        """
        total_data = sum(count_data.values())
        total_model = sum(count_model.values())

        # data側で多い順にソート
        sorted_data = sorted(count_data.items(), key=lambda x: x[1], reverse=True)
        top_data = sorted_data[:top_n]
        print(f"Pattern, DataCount(%), ModelCount(%) (top {top_n} by DataCount)")

        for k, c_d in top_data:
            c_m = count_model.get(k, 0)
            c_d_rate = (c_d / total_data) * 100.0 if total_data > 0 else 0.0
            c_m_rate = (c_m / total_model) * 100.0 if total_model > 0 else 0.0
            print(f"{k}, {c_d} ({c_d_rate:.2f}%), {c_m} ({c_m_rate:.2f}%)")

    print("\n=== Distribution Comparison: data vs learned model (ratio) ===")
    top_n = 10  # 上位10件など
    for i, bval in enumerate(betas_list):
        print(f"\n--- Beta index={i}, value={bval} ---")
        mask = bidx_full == i
        v_data = data_full[mask]
        count_data = count_potts_patterns(v_data, D, Q)

        # 学習後モデルからサンプリング
        v_model_3d = sample_from_learned_rbm(rbm, i, num_samples=2000, burn_in=50)
        count_model = count_potts_patterns(v_model_3d, D, Q)

        print_top_n_patterns_percentage(count_data, count_model, top_n=top_n)


if __name__ == "__main__":
    main()
