import glob
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")  # ファイル保存用のバックエンド
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import (DataLoader, Dataset, WeightedRandomSampler,
                              random_split)


# ===========================================================
# 1. GPU選択: 空きメモリの大きいGPUを選択。無ければCPU。
# ===========================================================
def pick_free_gpu() -> str:
    """
    複数GPUがある場合、空きメモリが最も大きいGPUを返す。
    GPUが無いか、mem_get_info未対応の場合は "cpu" を返す。
    """
    if not torch.cuda.is_available():
        return "cpu"
    try:
        device_count = torch.cuda.device_count()
        best_device = None
        best_free_mem = 0
        for i in range(device_count):
            free_mem, total_mem = torch.cuda.mem_get_info(i)
            if free_mem > best_free_mem:
                best_free_mem = free_mem
                best_device = i
        if best_device is None:
            return "cuda:0"
        return f"cuda:{best_device}"
    except RuntimeError:
        # mem_get_infoが未対応の環境など
        return "cuda:0"


# ===========================================================
# 2. RNA配列 <-> One-Hot ユーティリティ
# ===========================================================
def rna_seq_to_onehot(seq: str) -> torch.Tensor:
    """
    RNA配列を A,C,G,U=4状態とみなし、(length*4,) の One-Hot ベクトルに変換。
    """
    seq = seq.upper().replace("T", "U")
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    length = len(seq)
    out = torch.zeros(length * 4, dtype=torch.float32)
    for i, base in enumerate(seq):
        if base in mapping:
            idx = mapping[base]
            out[i * 4 + idx] = 1.0
        else:
            pass  # N等は未対処
    return out


def onehot_to_rna_seq(v: torch.Tensor) -> str:
    """
    One-Hot ベクトル (D*4,) を RNA配列文字列に変換。
    0->'A',1->'C',2->'G',3->'U'
    """
    mapping = ["A", "C", "G", "U"]
    L4 = v.size(0)
    if L4 % 4 != 0:
        raise ValueError("Dimension not multiple of 4.")
    D = L4 // 4
    v_2d = v.view(D, 4)
    cat_ids = v_2d.argmax(dim=1).tolist()
    seq = "".join(mapping[c] for c in cat_ids)
    return seq


# ===========================================================
# 3. Datasetクラス
# ===========================================================
class RnaSeqBetaDataset(Dataset):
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
                rc_ = float(row["read_counts"])
                round_data_map[round_num].append((seq_, rc_))
                length_counter[len(seq_)] += rc_

        if len(round_data_map) == 0:
            raise ValueError("No valid data found.")

        # mode_length
        self.mode_length = length_counter.most_common(1)[0][0]
        print(f"[INFO] mode_length = {self.mode_length}")

        # round番号を昇順にソート => beta_idx(0..)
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
                    data_list.append((oh, bidx, rc))

        self.data_list = data_list
        self.weights = [float(item[2]) for item in data_list]
        self._length = len(data_list)
        print(f"[INFO] Final usable data size = {self._length}")

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        oh, bidx, _ = self.data_list[idx]
        return oh, bidx

    def get_weights(self) -> List[float]:
        return self.weights

    def get_num_betas(self) -> int:
        return self.num_betas

    def get_mode_length(self) -> int:
        return self.mode_length

    def get_rounds_sorted(self) -> List[int]:
        return self.rounds_sorted

    @staticmethod
    def _extract_round(fname: str) -> int:
        """
        ファイル名から r"(\d+)R" 形式でラウンド番号を抽出。
        例: "10R_aptamers.csv" -> round_num=10
        """
        m = re.search(r"(\d+)R", fname)
        if m:
            return int(m.group(1))
        return None


# ===========================================================
# 4. BetaSchedule (βを学習パラメータとして管理)
# ===========================================================
class BetaSchedule(nn.Module):
    def __init__(self, K: int):
        """
        K 個の β (roundごと) を管理。
        diff_params[i] >= 0 を保証するために softplus を使用し、
        累積しながら単調増加な β を構築:
          betas[0] = 1.0
          betas[i] = betas[i-1] + softplus(diff_params[i-1])
        """
        super().__init__()
        self.K = K
        if K > 1:
            self.diff_params = nn.Parameter(torch.zeros(K - 1))
        else:
            self.diff_params = None

    def forward(self) -> torch.Tensor:
        """
        βを (K,) の Tensor として返す。
        """
        if self.K == 1:
            # βがひとつしかない場合は 1.0 固定
            return torch.tensor([1.0], device=next(self.parameters()).device)

        # (K-1)次元の diff_params を softplus で正に変換し、1.0を加えて累積和
        diffs = F.softplus(self.diff_params)
        betas = [torch.tensor(1.0, device=diffs.device)]
        for i in range(self.K - 1):
            new_beta = betas[-1] + diffs[i]
            betas.append(new_beta)
        return torch.stack(betas)


# ===========================================================
# 5. BetaPottsRBM (ベクトル化に注力)
# ===========================================================
class BetaPottsRBM(nn.Module):
    """
    Free Energy:
      F(v; β) = - [
          Σ_{i,k}(b_v[i,k]*v_{i,k})
          + (1/β)*Σ_j softplus( β*(b_h[j] + Σ_{i,k}W[i,k,j]*v_{i,k}) )
        ]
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
        """
        Args:
          D, Q: 可視層の次元(D×Q)。D=ポジション数, Q=アルファベットサイズ(=4など)
          hidden_units: 隠れユニット数
          num_betas: βの数(SELEX round数)
          reg_lambda: 重みに対するL2_1正則化強度
          beta_reg_lambda: βの値(例: (β-1)^2)に対する正則化強度
          beta_dist_reg_lambda: β間の距離が過剰に狭くなるのを防ぐ正則化強度
        """
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.reg_lambda = reg_lambda
        self.beta_reg_lambda = beta_reg_lambda
        self.beta_dist_reg_lambda = beta_dist_reg_lambda

        scale = 0.01
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(torch.zeros(hidden_units))

        self.beta_schedule = BetaSchedule(num_betas)

    def sample_h(self, v: torch.Tensor, beta_idx: torch.Tensor):
        """
        p(h_j=1|v) = sigmoid( β*(Σ_{i,k} W[i,k,j]*v_{i,k} + b_h[j]) )
        """
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)

        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]  # shape=(B,)

        # einsumにより (B,D,Q) x (D,Q,hidden) -> (B,hidden)
        linear = torch.einsum("bdq,dqh->bh", v_3d, self.W) + self.b_h
        linear = linear * betas_for_batch.unsqueeze(1)  # ブロードキャスト
        p_h = torch.sigmoid(linear)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor, beta_idx: torch.Tensor):
        """
        p(v_{i,k}=1|h) = softmax( β*( b_v[i,k] + Σ_j W[i,k,j]*h_j ) )  (各i,k)
        ここをベクトル化:
        1) (B,hidden) x (D,Q,hidden) => (B,D,Q)  (einsum)
        2) reshape -> (B*D, Q) にし、softmax→multinomial を一括処理
        """
        B = h.size(0)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]  # (B,)

        # (B, hidden) x (D,Q,hidden) -> (B,D,Q)
        linear_v = torch.einsum("bh,dqh->bdq", h, self.W) + self.b_v

        # βをブロードキャスト掛け (B,1,1)
        linear_v = linear_v * betas_for_batch.view(B, 1, 1)

        # (B*D, Q) にreshapeして、行方向にsoftmax
        logits_2d = linear_v.view(B * self.D, self.Q)  # (B*D, Q)
        probs_2d = F.softmax(logits_2d, dim=1)  # (B*D, Q)

        # 多項分布サンプリング (B*D 個のカテゴリ)
        cat_ids_2d = torch.multinomial(probs_2d, 1)  # shape=(B*D,1)

        # scatterによりOne-Hotに変換
        oh_2d = torch.zeros_like(probs_2d).scatter_(1, cat_ids_2d, 1.0)  # (B*D, Q)

        # (B,D,Q) に戻す
        v_out = oh_2d.view(B, self.D, self.Q)
        p_out = probs_2d.view(B, self.D, self.Q)

        # さらに (B, D*Q) にリシェイプして返す
        return v_out.view(B, -1), p_out.view(B, -1)

    def forward(self, v: torch.Tensor, beta_idx: torch.Tensor):
        h, p_h = self.sample_h(v, beta_idx)
        v_recon, p_v = self.sample_v(h, beta_idx)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        """
        F(v; β) = - [
          Σ_{i,k}(b_v[i,k]*v_{i,k})
          + (1/β)*Σ_j softplus( β*(b_h[j] + Σ_{i,k}W[i,k,j]*v_{i,k}) )
        ]
        """
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)
        all_betas = self.beta_schedule()
        betas_for_batch = all_betas[beta_idx]  # shape=(B,)

        # visible bias項
        vbias_term = (v_3d * self.b_v).sum(dim=(1, 2))  # (B,)

        # hidden項
        linear = torch.einsum("bdq,dqh->bh", v_3d, self.W) + self.b_h
        scaled_lin = linear * betas_for_batch.unsqueeze(1)
        hidden_term = F.softplus(scaled_lin).sum(dim=1)

        # -(vbias + hidden_term/β)
        free_en = -(vbias_term + hidden_term / betas_for_batch)
        return free_en

    def free_energy_mean(self, v: torch.Tensor, bidx: torch.Tensor) -> torch.Tensor:
        return self.free_energy(v, bidx).mean()

    # --- 正則化 ---
    def l2_1_regularization(self) -> torch.Tensor:
        if self.reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        reg_val = 0.0
        # 例: L^2_1 = Σ_j ( Σ_{i,k} |W[i,k,j]| )^2
        for j in range(self.hidden_units):
            group_l1 = self.W[:, :, j].abs().sum()
            reg_val += group_l1**2
        return 0.5 * self.reg_lambda * reg_val

    def beta_all_regularization(self) -> torch.Tensor:
        """
        全てのβに対して (β - 1)^2 の正則化を加算する例。
        """
        if self.beta_reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        all_betas = self.beta_schedule()
        diff = all_betas - 1.0
        return self.beta_reg_lambda * (diff**2).sum()

    def beta_dist_regularization(self) -> torch.Tensor:
        """
        β同士が過剰に近づきすぎるのを防ぐペナルティ。
        隣接β間の距離が小さいほど、1/(dist^2) でペナルティを課す。
        """
        if self.beta_dist_reg_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        all_betas = self.beta_schedule()
        if len(all_betas) < 2:
            return torch.tensor(0.0, device=self.W.device)

        dist_sum = 0.0
        for i in range(len(all_betas) - 1):
            dist = all_betas[i + 1] - all_betas[i]
            dist_sum += 1.0 / (dist * dist + 1e-6)
        return self.beta_dist_reg_lambda * dist_sum

    def regularization_loss(self) -> torch.Tensor:
        """
        必要な正則化項を全部合算して返す。
        """
        # 例: beta_all_regularization + beta_dist_regularization を使用
        reg_val = self.l2_1_regularization()
        reg_val += self.beta_all_regularization()
        reg_val += self.beta_dist_regularization()
        return reg_val


# ===========================================================
# 6. 各種関数: CD, 再構成誤差, etc.
# ===========================================================
def compute_loss(
    rbm: BetaPottsRBM,
    v0: torch.Tensor,
    bidx0: torch.Tensor,
    vk: torch.Tensor,
    bidxk: torch.Tensor,
):
    F0 = rbm.free_energy_mean(v0, bidx0)
    Fk = rbm.free_energy_mean(vk, bidxk)
    cd_loss = F0 - Fk
    reg_loss = rbm.regularization_loss()
    total_loss = cd_loss + reg_loss
    return total_loss, F0.detach(), Fk.detach()


def reconstruction_error(
    rbm: BetaPottsRBM, v_batch: torch.Tensor, bidx_batch: torch.Tensor
) -> float:
    """
    1-step サンプリングでの可視層再構成誤差 (カテゴリの不一致率) の例
    """
    rbm.eval()
    with torch.no_grad():
        h, _ = rbm.sample_h(v_batch, bidx_batch)
        v_recon, _ = rbm.sample_v(h, bidx_batch)
        B = v_batch.size(0)
        D = rbm.D
        Q = rbm.Q
        orig_cat = v_batch.view(B, D, Q).argmax(dim=2)
        recon_cat = v_recon.view(B, D, Q).argmax(dim=2)
        mismatches = (orig_cat != recon_cat).sum().item()
        mismatch_fraction = mismatches / (B * D)
    return mismatch_fraction


def sample_from_rbm(
    rbm: BetaPottsRBM, beta_idx: int, num_samples=1000, burn_in=50, device="cpu"
):
    """
    学習済み RBM から あるラウンド(beta_idx)に対応する β で num_samples サンプル生成
    """
    rbm.eval()
    D, Q = rbm.D, rbm.Q
    init_v = torch.zeros(num_samples, D * Q, device=device)
    # 適当なOne-Hot初期化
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


def print_top_n_patterns(
    data_count: Dict[str, float],
    model_count: Dict[str, float],
    top_n=10,
    out_file: str = None,
):
    """
    データ側で頻度の高い順にtop_nを表示し、モデルでの頻度も併記。
    """
    output_lines = []
    total_data = sum(data_count.values())
    total_model = sum(model_count.values())
    sorted_data = sorted(data_count.items(), key=lambda x: x[1], reverse=True)
    output_lines.append(
        f"[Top {top_n} by data freq]  Seq | data_count(%) | model_count(%)"
    )
    for i in range(min(top_n, len(sorted_data))):
        seq, c_d = sorted_data[i]
        c_m = model_count.get(seq, 0.0)
        rate_d = (c_d / total_data) * 100 if total_data > 0 else 0.0
        rate_m = (c_m / total_model) * 100 if total_model > 0 else 0.0
        output_lines.append(
            f"  {seq}, {c_d:.2f}({rate_d:.2f}%), {c_m:.2f}({rate_m:.2f}%)"
        )

    output_str = "\n".join(output_lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str)


def print_top_n_patterns_by_model(
    model_count: Dict[str, float],
    data_count: Dict[str, float],
    top_n=10,
    out_file: str = None,
):
    """
    モデルのサンプリング結果 (model_count) の上位top_n個について、
    各配列が元データ (data_count) で何%あったかも併せて表示する。
    """
    output_lines = []
    total_model = sum(model_count.values())
    total_data = sum(data_count.values())

    # モデル側の頻度 (value) が高い順にソート
    sorted_by_model = sorted(model_count.items(), key=lambda x: x[1], reverse=True)

    output_lines.append(
        f"[Top {top_n} by model freq]  Seq | model_count(%) | data_count(%)"
    )
    for i in range(min(top_n, len(sorted_by_model))):
        seq, c_m = sorted_by_model[i]
        c_d = data_count.get(seq, 0.0)
        rate_m = (c_m / total_model) * 100 if total_model > 0 else 0.0
        rate_d = (c_d / total_data) * 100 if total_data > 0 else 0.0
        output_lines.append(
            f"  {seq}, {c_m:.2f}({rate_m:.2f}%), {c_d:.2f}({rate_d:.2f}%)"
        )

    output_str = "\n".join(output_lines) + "\n"
    if out_file:
        with open(out_file, "a") as f:
            f.write(output_str)
    else:
        print(output_str)


def stats_str(arr: np.ndarray, name: str) -> str:
    """
    通常の平均, 標準偏差, min, max
    """
    return (
        f"{name}: mean={arr.mean():.6f}, std={arr.std():.6f}, "
        f"min={arr.min():.6f}, max={arr.max():.6f}"
    )


def stats_abs_str(arr: np.ndarray, name: str) -> str:
    """
    絶対値の平均, 分散 (もしくは標準偏差)
    """
    abs_arr = np.abs(arr)
    abs_mean = abs_arr.mean()
    abs_var = abs_arr.var()
    return f"{name}_abs: abs_mean={abs_mean:.6f}, abs_var={abs_var:.6f}"


def print_distribution_comparison(
    rbm: BetaPottsRBM,
    data_counts_map: List[Dict[str, float]],
    round_list: List[int],
    output_file: str,
    samples_per_round: int,
    device: str,
    top_n: int = 50,
):
    """
    指定した samples_per_round だけ各βごとにサンプリングし、
    モデルとデータ分布の比較を output_file に書き出す。
    さらに β や重みの統計情報(絶対値の平均等)を出力。
    """
    # (1) βの情報出力
    all_betas = rbm.beta_schedule().detach().cpu().numpy()
    w_data = rbm.W.detach().cpu().numpy()
    b_v_data = rbm.b_v.detach().cpu().numpy()
    b_h_data = rbm.b_h.detach().cpu().numpy()

    with open(output_file, "w") as f:
        f.write("=== Distribution Comparison at this epoch ===\n\n")
        f.write("** Beta values **\n")
        for i, r_ in enumerate(round_list):
            f.write(f"  round={r_}, beta_idx={i}, Beta={all_betas[i]:.4f}\n")

        # 重みパラメータの統計
        f.write("\n** Weight statistics **\n")
        f.write(stats_str(w_data, "W") + "\n")
        f.write(stats_abs_str(w_data, "W") + "\n")
        f.write(stats_str(b_v_data, "b_v") + "\n")
        f.write(stats_abs_str(b_v_data, "b_v") + "\n")
        f.write(stats_str(b_h_data, "b_h") + "\n")
        f.write(stats_abs_str(b_h_data, "b_h") + "\n\n")

    # (2) モデルからサンプリング & 頻度比較
    model_counts_map = [defaultdict(float) for _ in range(len(round_list))]
    for bidx in range(len(round_list)):
        v_samps = sample_from_rbm(
            rbm, bidx, num_samples=samples_per_round, burn_in=50, device=device
        )
        seq_list = []
        for i in range(samples_per_round):
            seq_i = onehot_to_rna_seq(v_samps[i])
            seq_list.append(seq_i)
        # カウント
        for s in seq_list:
            model_counts_map[bidx][s] += 1.0

    # データを追記モードで書き込み
    with open(output_file, "a") as f:
        top_n_str = f"\n[Compare top {top_n} patterns]\n"
        f.write(top_n_str)
        for bidx in range(len(round_list)):
            f.write(f"\n--- Round={round_list[bidx]} => beta_idx={bidx} ---\n")
            f.flush()
            # 既存のprint_top_n_patternsなどに out_file=... で追記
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


# ===========================================================
# 8. 学習のメインルーチン (PCDをβごとにバッチ分割) + レポート出力
# ===========================================================
def main(resume: bool = True):
    # 例: データフォルダそのものへ保存したい場合は data_dir を出力先に指定
    data_dir = "./toy_data_10_log"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_10"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_20"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_30"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./toy_data_40"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./rna_csv"  # <- データフォルダ（CSVがある場所）
    # data_dir = "./rna_csv_log"  # <- データフォルダ（CSVがある場所）
    output_dir = os.path.join(data_dir, "Result")
    os.makedirs(output_dir, exist_ok=True)

    device = pick_free_gpu()
    print(f"[INFO] Using device={device}")

    # (A) データセット
    dataset = RnaSeqBetaDataset(data_dir)
    D = dataset.get_mode_length()
    Q = 4
    num_betas = dataset.get_num_betas()
    round_list = dataset.get_rounds_sorted()

    weights = dataset.get_weights()
    total_len = len(dataset)
    train_len = int(0.9 * total_len)
    val_len = total_len - train_len
    print(f"[INFO] Total data size = {total_len}, Train={train_len}, Val={val_len}")

    ds_train, ds_val = random_split(
        dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )
    train_weights = [weights[i] for i in ds_train.indices]
    val_weights = [weights[i] for i in ds_val.indices]
    batch_size = 1024 * 8

    sample_count_train = (train_len // batch_size + 1) * batch_size
    sample_count_val = (val_len // batch_size + 1) * batch_size

    sampler_train = WeightedRandomSampler(
        train_weights, num_samples=sample_count_train, replacement=True
    )
    sampler_val = WeightedRandomSampler(
        val_weights, num_samples=sample_count_val, replacement=True
    )

    train_loader = DataLoader(
        ds_train, batch_size=batch_size, sampler=sampler_train, drop_last=False
    )
    val_loader = DataLoader(
        ds_val, batch_size=batch_size, sampler=sampler_val, drop_last=False
    )

    # (B) モデル
    hidden_units = D * 2
    reg_lambda = 1e-3
    beta_reg_lambda = 1e-5
    beta_dist_reg_lambda = 1e-3  # β間距離を保つペナルティの強度
    rbm = BetaPottsRBM(
        D,
        Q,
        hidden_units,
        num_betas,
        reg_lambda=reg_lambda,
        beta_reg_lambda=beta_reg_lambda,
        beta_dist_reg_lambda=beta_dist_reg_lambda,
    ).to(device)

    # (C) 学習設定
    use_pcd = True
    cd_steps = 2
    epochs = 20000

    # -- 学習率をパラメータグループごとに設定 --
    lr_main = 1e-2  # RBM本体用の学習率
    lr_beta = 1e-3  # βパラメータ用の学習率

    # -- Optimizer: パラメータグループを分ける --
    #  diff_params が None のケース (num_betas=1) では別LRを設定しても影響なし
    param_groups = [
        {"params": [rbm.W, rbm.b_v, rbm.b_h], "lr": lr_main}  # メインパラメータ
    ]
    if rbm.beta_schedule.diff_params is not None:
        param_groups.append({"params": rbm.beta_schedule.diff_params, "lr": lr_beta})

    optimizer = optim.Adam(param_groups)

    # (C') OneCycleLR スケジューラ
    #   - steps_per_epoch = len(train_loader)
    #   - total_steps = steps_per_epoch * epochs
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs

    # 一括で max_lr を指定する場合 (パラメータグループがある場合は list でも可)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=(
            [lr_main, lr_beta] if rbm.beta_schedule.diff_params is not None else lr_main
        ),
        total_steps=total_steps,
        pct_start=0.3,  # 学習率を上昇させる期間の割合の例
        anneal_strategy="cos",
        div_factor=10.0,  # 初期学習率を max_lr の 1/div_factor に設定
        final_div_factor=1e2,
    )

    # チェックポイントのロード
    start_epoch = 0
    if resume:
        # パターンに合致するファイルを列挙
        ckpt_pattern = os.path.join(output_dir, "checkpoint_epoch_*.pth")
        ckpt_files = glob.glob(ckpt_pattern)
        if len(ckpt_files) > 0:
            # ファイル名から epoch を抜き出し、最大のものを選ぶ
            epochs_found = []
            for cf in ckpt_files:
                m = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(cf))
                if m:
                    ep_num = int(m.group(1))
                    epochs_found.append((ep_num, cf))
            if len(epochs_found) > 0:
                epochs_found.sort(key=lambda x: x[0])  # epoch番号でソート
                latest_epoch, latest_file = epochs_found[-1]
                checkpoint = torch.load(latest_file, map_location=device)
                rbm.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                start_epoch = checkpoint["epoch"] + 1
                print(f"[INFO] Resumed from {latest_file} (epoch={latest_epoch})")

    # (D) PCD用バッファ: ベクトル化した初期化 (βごと)
    if use_pcd:
        chain_count = batch_size
        persistent_buffers = []
        for _ in range(num_betas):
            cats_2d = torch.randint(0, Q, (chain_count, D), device=device)
            one_hot_init = F.one_hot(cats_2d, num_classes=Q).float()
            one_hot_init = one_hot_init.view(chain_count, D * Q)
            persistent_buffers.append(one_hot_init)
    else:
        persistent_buffers = None

    # データ側配列頻度(ラウンド別)
    data_counts_map = [defaultdict(float) for _ in range(num_betas)]
    for oh, bidx, rc in dataset.data_list:
        seq_str = onehot_to_rna_seq(oh)
        data_counts_map[bidx][seq_str] += rc

    # ログ用リスト
    train_loss_history = []
    val_loss_history = []
    train_recon_history = []
    val_recon_history = []

    # (E) 学習ループ
    for ep in range(start_epoch, epochs):
        rbm.train()
        sum_loss = 0.0
        count_train = 0

        for batch_idx, (v_batch, bidx_batch) in enumerate(train_loader):
            B = v_batch.size(0)
            count_train += B

            v_batch = v_batch.to(device)
            bidx_batch = bidx_batch.to(device)

            optimizer.zero_grad()

            unique_betas = bidx_batch.unique()
            total_batch_loss = 0.0

            # βごとにCDを実行
            for b in unique_betas:
                mask = bidx_batch == b
                v_sub = v_batch[mask]
                this_size = v_sub.size(0)

                if use_pcd:
                    buf = persistent_buffers[b][:this_size]
                    for _ in range(cd_steps):
                        buf, _ = rbm(
                            buf,
                            torch.full(
                                (this_size,), b, device=device, dtype=torch.long
                            ),
                        )
                    persistent_buffers[b][:this_size] = buf
                    neg_samples = buf
                    neg_beta_idx = torch.full(
                        (this_size,), b, device=device, dtype=torch.long
                    )
                else:
                    neg_samples = v_sub.clone()
                    neg_beta_idx = torch.full(
                        (this_size,), b, device=device, dtype=torch.long
                    )
                    for _ in range(cd_steps):
                        neg_samples, _ = rbm(neg_samples, neg_beta_idx)

                batch_loss, _, _ = compute_loss(
                    rbm,
                    v_sub,
                    torch.full((this_size,), b, device=device, dtype=torch.long),
                    neg_samples,
                    neg_beta_idx,
                )
                total_batch_loss += batch_loss * float(this_size)

            total_batch_loss = total_batch_loss / float(B)
            total_batch_loss.backward()
            optimizer.step()
            scheduler.step()

            sum_loss += total_batch_loss.item() * B

        avg_train_loss = sum_loss / count_train

        # 検証
        rbm.eval()
        sum_val_loss = 0.0
        sum_val_count = 0
        with torch.no_grad():
            for v_batch, bidx_batch in val_loader:
                B = v_batch.size(0)
                sum_val_count += B
                v_batch = v_batch.to(device)
                bidx_batch = bidx_batch.to(device)

                neg_samples = v_batch.clone()
                for _ in range(cd_steps):
                    neg_samples, _ = rbm(neg_samples, bidx_batch)
                val_loss, _, _ = compute_loss(
                    rbm, v_batch, bidx_batch, neg_samples, bidx_batch
                )
                sum_val_loss += val_loss.item() * B

        avg_val_loss = sum_val_loss / sum_val_count if sum_val_count > 0 else 0.0

        # 再構成誤差 (train)
        sum_recon_train = 0.0
        cnt_recon_train = 0
        with torch.no_grad():
            for v_batch, bidx_batch in train_loader:
                B = v_batch.size(0)
                cnt_recon_train += B
                v_batch = v_batch.to(device)
                bidx_batch = bidx_batch.to(device)
                err = reconstruction_error(rbm, v_batch, bidx_batch)
                sum_recon_train += err * B
        avg_train_recon = sum_recon_train / cnt_recon_train

        # 再構成誤差 (val)
        sum_recon_val = 0.0
        cnt_recon_val = 0
        with torch.no_grad():
            for v_batch, bidx_batch in val_loader:
                B = v_batch.size(0)
                cnt_recon_val += B
                v_batch = v_batch.to(device)
                bidx_batch = bidx_batch.to(device)
                err = reconstruction_error(rbm, v_batch, bidx_batch)
                sum_recon_val += err * B
        avg_val_recon = sum_recon_val / cnt_recon_val if cnt_recon_val > 0 else 0.0

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        train_recon_history.append(avg_train_recon)
        val_recon_history.append(avg_val_recon)

        # チェックポイント保存
        ckpt_path = os.path.join(output_dir, f"checkpoint_epoch_{ep}.pth")
        torch.save(
            {
                "epoch": ep,
                "model_state_dict": rbm.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            ckpt_path,
        )

        learned_betas = rbm.beta_schedule().detach().cpu().numpy()
        print(
            f"[Epoch {ep}/{epochs}] "
            + f"train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, "
            + f"train_recon={avg_train_recon:.4f}, val_recon={avg_val_recon:.4f}, "
            + f"betas={learned_betas}"
        )

        # (F) 指定エポックごとに(サンプリング, 分布比較, ベータ&重み統計)を出力
        if ep > 0 and ((ep % 20 == 0) or (ep == epochs - 1)):
            # 途中エポックは1000サンプル、最終エポックは10000サンプル
            top_n = 50  # 上位50個のパターンを表示
            if ep < epochs - 1:
                samples_per_round = 1000
            else:
                samples_per_round = 10000

            dist_comp_file = os.path.join(
                output_dir, f"distribution_comparison_epoch_{ep}.txt"
            )
            print_distribution_comparison(
                rbm=rbm,
                data_counts_map=data_counts_map,
                round_list=round_list,
                output_file=dist_comp_file,
                samples_per_round=samples_per_round,
                device=device,
                top_n=top_n,
            )
            print(f"[INFO] Saved distribution comparison to {dist_comp_file}")

        # グラフ描画
        if ep > 0 and (ep % 50 == 0 or ep == epochs - 1):
            fig_path = os.path.join(output_dir, f"training_curves_epoch_{ep}.png")
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.plot(train_loss_history, label="Train Loss")
            plt.plot(val_loss_history, label="Val Loss")
            plt.title("CD Loss vs Epoch")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(train_recon_history, label="Train Recon Error")
            plt.plot(val_recon_history, label="Val Recon Error")
            plt.title("Reconstruction Error vs Epoch")
            plt.xlabel("Epoch")
            plt.ylabel("Error Rate")
            plt.legend()

            plt.tight_layout()
            plt.savefig(fig_path, dpi=150)
            plt.close()
            print(f"[INFO] Saved training curve to {fig_path}")

    # 最終エポック終了後のレポート
    final_betas = rbm.beta_schedule().detach().cpu().numpy()
    print("\n=== Learned Beta values ===")
    for i, r_ in enumerate(round_list):
        print(f"  round={r_} -> beta_idx={i}, Beta={final_betas[i]:.4f}")

    print("\n[Done]")


if __name__ == "__main__":
    # Trueにすると、checkpointがあればロードして続行
    main(resume=False)
