import csv
import os
from collections import defaultdict
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_one_hot_init(
    batch_size: int, D: int, Q: int, device="cpu"
) -> torch.Tensor:
    """
    (batch_size, D)の整数カテゴリをランダム生成し、
    one-hot (batch_size, D*Q) にして返す。
    """
    cats_2d = torch.randint(0, Q, (batch_size, D), device=device)
    one_hot_init = F.one_hot(cats_2d, num_classes=Q).float().view(batch_size, D * Q)
    return one_hot_init


def onehot_to_rna_seq(v: torch.Tensor) -> str:
    """
    One-Hot ベクトル (D*4,) を RNA配列文字列(A,C,G,U)に変換。
    """
    mapping = ["A", "C", "G", "U"]
    B4 = v.size(0)
    if B4 % 4 != 0:
        raise ValueError("Dimension not multiple of 4.")
    D = B4 // 4
    v_2d = v.view(D, 4)
    cat_ids = v_2d.argmax(dim=1).tolist()
    seq = "".join(mapping[c] for c in cat_ids)
    return seq


class SimplePottsRBM(nn.Module):
    """
    可視層: (D,Q) -> Dサイト×Q状態(A,C,G,Uなど)
    隠れ層: Bernoulli
    """

    def __init__(self, D: int, Q: int, hidden_units: int):
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units

        scale = 3.0
        # 重み行列: (D,Q,hidden)
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(torch.zeros(hidden_units))

    def sample_h(self, v: torch.Tensor, beta: float):
        """
        p(h_j=1|v) = sigmoid( beta*(Σ_{i,k} W[i,k,j]*v_{i,k} + b_h[j]) )
        """
        B = v.size(0)
        v_3d = v.view(B, self.D, self.Q)
        # (B,D,Q) x (D,Q,hidden) => (B, hidden)
        linear = torch.einsum("bdq,dqh->bh", v_3d, self.W) + self.b_h
        linear = beta * linear
        p_h = torch.sigmoid(linear)
        h = torch.bernoulli(p_h)
        return h

    def sample_v(self, h: torch.Tensor, beta: float):
        """
        p(v_{i,k}=1|h) = softmax( beta*(b_v[i,k] + Σ_j W[i,k,j]*h_j ) ) over k
        ベクトル化:
          (B,hidden) x (D,Q,hidden) => (B,D,Q)
          => reshape->(B*D, Q) => softmax => multinomial
        """
        B = h.size(0)
        linear_v = torch.einsum("bh,dqh->bdq", h, self.W) + self.b_v
        linear_v = beta * linear_v
        logits_2d = linear_v.view(B * self.D, self.Q)
        probs_2d = F.softmax(logits_2d, dim=1)
        cat_ids_2d = torch.multinomial(probs_2d, 1)  # (B*D,1)
        oh_2d = torch.zeros_like(probs_2d).scatter_(1, cat_ids_2d, 1.0)  # one-hot
        v_out = oh_2d.view(B, self.D * self.Q)
        return v_out

    def gibbs_sampling(self, v_init: torch.Tensor, beta: float, steps: int = 100):
        """
        v_init -> steps回のGibbsサンプリングを行い、最終vを返す (burn-inも兼ねる)
        """
        v = v_init.clone()
        for _ in range(steps):
            h = self.sample_h(v, beta)
            v = self.sample_v(h, beta)
        return v


def generate_toy_csv_data(
    num_rounds: int = 3,
    length: int = 20,
    Q: int = 4,
    hidden_units: int = 5,
    samples_per_round: int = 10000,
    burn_in: int = 100,
    betas: List[float] = None,
    output_dir: str = "./toy_data",
):
    """
    - length=10 の配列長、Q=4状態(A,C,G,U)のRBMを乱数初期化
    - num_rounds のラウンドに対して, 各ラウンドにβを割り当て
    - 各ラウンドでサンプルを生成 (samples_per_round個)
    - 重複するシーケンスをカウントして read_counts とし, CSVに書き出す
    """

    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) ランダム初期化したRBM
    rbm = SimplePottsRBM(D=length, Q=Q, hidden_units=hidden_units).to(device)
    rbm.eval()  # サンプリングのみ

    # 2) βの設定
    if betas is None:
        # 例: round=1..num_rounds に対して等間隔で1.0～2.0
        # もちろん好きにランダム生成してもOK
        betas = np.linspace(1.0, 2.0, num_rounds).tolist()

    print("[INFO] betas:", betas)

    for r in range(num_rounds):
        beta_r = betas[r]

        # 3) サンプリングの初期化
        #    (samples_per_round, length*Q) のOne-Hotをランダム生成
        init_v = generate_one_hot_init(samples_per_round, length, Q, device=device)

        # 4) ギブスサンプリング (burn-in込み)
        v_samps = rbm.gibbs_sampling(init_v, beta=beta_r, steps=burn_in)

        # 5) シーケンスをカウント
        seq_count_map = defaultdict(int)
        v_samps_cpu = v_samps.cpu()
        for i in range(samples_per_round):
            seq_i = onehot_to_rna_seq(v_samps_cpu[i])
            seq_count_map[seq_i] += 1

        # 6) CSV書き出し
        #    ファイル名に “(r+1)R” を付与 => ex. toy_data/1R.csv
        round_file = os.path.join(output_dir, f"{r+1}R.csv")
        with open(round_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["", "", "Aptamer_sequence", "read_counts"])
            for seq_, cnt_ in seq_count_map.items():
                writer.writerow(["", "", seq_, cnt_])

        print(
            f"[INFO] Saved Round {r+1} => {round_file} (unique_seq={len(seq_count_map)})"
        )


def main() -> None:
    """Entry point used by CLI wrappers."""

    # 実行例:
    # - 3ラウンド, 配列長10, 4状態, hidden_units=5
    # - 各ラウンド 2000サンプル => CSVにまとめる
    generate_toy_csv_data(
        num_rounds=3,
        length=5,
        Q=4,
        hidden_units=5,
        samples_per_round=100000,
        burn_in=100,
        betas=None,  # None => linspace(1.0,2.0)
        output_dir="./toy_data_40",
    )
    print("[INFO] Toy CSV data generation done.")


if __name__ == "__main__":
    main()
