#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_energy_vs_readcount_and_enrichment.py (Simplified Version)

目的：
split_info.jsonに基づき、訓練/テストデータを区別して相関を可視化する。
- ReLU Energyと実験値（RC/Enrichment）の相関をプロット (全2枚)
- 相関係数とp値、フィット直線を訓練/テストデータで個別に計算・表示
- ラウンドごとに異なるリードカウント閾値を設定可能
"""
from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Counter as CounterType
from typing import List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

# Emit import-time deprecation warning for the legacy CLI.
warn_legacy_module(__name__)

# ====================================================================
# ユーザー設定項目
# ====================================================================
DATA_DIR = Path("./RAPT3")
CKPT_DIR = DATA_DIR / Path(
    "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
)
EPOCH = 199999
CKPT_PATH = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"
SPLIT_JSON = DATA_DIR / "split_info.json"

FASTQ_DATA_DIR = DATA_DIR / "fastq"
FINAL_ROUND, PREV_ROUND = 5, 4
FORWARD_PRIMER = "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG".replace("T", "U")
REVERSE_PRIMER = "TATGTGCGCATACATGGATCCTC".replace("T", "U")
SEQ_LEN, ALPHABET_SIZE = 40, 4
VISIBLE_UNITS = SEQ_LEN * ALPHABET_SIZE
ALPHABET_MAP = {n: i for i, n in enumerate("ACGU")}

BATCH_SIZE = 1024
MIN_READ_COUNT_PREV = 5
MIN_READ_COUNT_FINAL = 5

OUTPUT_DIR = CKPT_DIR
ROUND_REGEX = re.compile(r"(\d+)R")


# ====================================================================
# <<< 変更点: モデル定義をシンプルなものに戻す >>>
# ====================================================================
class FitnessRBM(nn.Module):
    """適応度エネルギー E(s) を計算するためのRBMモデル (ReLU)"""

    def __init__(self, n_vis: int, n_hid: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_vis, n_hid))
        self.b_v = nn.Parameter(torch.zeros(n_vis))
        self.b_h = nn.Parameter(torch.zeros(n_hid))

    def energy(self, v_batch: torch.Tensor) -> torch.Tensor:
        v_b = torch.matmul(v_batch, self.b_v)
        wx_b = torch.matmul(v_batch, self.W) + self.b_h
        hidden_term = torch.sum(F.relu(wx_b), dim=1)
        return -v_b - hidden_term


def load_rbm_model(ckpt_path: Path, n_vis: int, n_hid: int, device: torch.device) -> FitnessRBM:
    print(f"モデルのチェックポイントを読み込み中: {ckpt_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path}")
    model = FitnessRBM(n_vis, n_hid).to(device)
    state_dict = torch.load(ckpt_path, map_location=device).get(
        "model_state_dict", torch.load(ckpt_path, map_location=device)
    )

    # E系パラメータのみを読み込む
    model_sd = model.state_dict()
    model_sd["W"].copy_(state_dict["W"].reshape(n_vis, n_hid))
    model_sd["b_v"].copy_(state_dict["b_v"].flatten())
    model_sd["b_h"].copy_(state_dict["b_h"])
    model.load_state_dict(model_sd)
    model.eval()
    return model


def calculate_energies(
    sequences: List[str], model: FitnessRBM, device: torch.device
) -> pd.DataFrame:
    print(f"{len(sequences)} 件の配列についてエネルギーを計算中...")
    energies_relu = []
    with torch.no_grad():
        for i in tqdm(range(0, len(sequences), BATCH_SIZE), desc="  - エネルギー計算中"):
            v_batch = torch.stack([seq_to_onehot(s) for s in sequences[i : i + BATCH_SIZE]]).to(
                device
            )
            energies_relu.extend(model.energy(v_batch).cpu().numpy())
    return pd.DataFrame({"sequence": sequences, "energy": energies_relu})


def seq_to_onehot(seq: str) -> torch.Tensor:
    one_hot = torch.zeros(VISIBLE_UNITS, dtype=torch.float32)
    for i, nucleotide in enumerate(seq.upper()):
        if nucleotide in ALPHABET_MAP:
            one_hot[i * ALPHABET_SIZE + ALPHABET_MAP[nucleotide]] = 1.0
    return one_hot


def load_split_info(split_json_path: Path) -> Tuple[Set[str], Set[str]]:
    if not split_json_path.exists():
        raise FileNotFoundError(f"Split info file not found: {split_json_path}")
    with split_json_path.open("r", encoding="utf-8") as f:
        split_data = json.load(f)
    train_seqs, test_seqs = set(split_data.get("train_seqs", [])), set(
        split_data.get("test_seqs", [])
    )
    print(f"[INFO] Loaded split info: {len(train_seqs)} train, {len(test_seqs)} test sequences.")
    return train_seqs, test_seqs


def calculate_experimental_data(
    fastq_dir: Path,
    final_round: int,
    prev_round: int,
    min_count_prev: int,
    min_count_final: int,
    train_seqs: Set[str],
    test_seqs: Set[str],
) -> pd.DataFrame:
    print("実験データを計算中...")

    def parse_round_data(r: int) -> CounterType[str]:
        r_counts = Counter()
        files = [
            f
            for f in fastq_dir.glob("*.fastq*")
            if (m := ROUND_REGEX.search(f.name)) and int(m.group(1)) == r
        ]
        if not files:
            raise FileNotFoundError(f"Round {r} のFASTQファイルが見つかりません。")
        print(f"  - Round {r} を処理中...")
        for fq_path in tqdm(files, desc=f"    - Parsing R{r}"):
            with (
                gzip.open(fq_path, "rt") if str(fq_path).endswith(".gz") else open(fq_path, "rt")
            ) as fh:
                for i, line in enumerate(fh):
                    if i % 4 == 1:
                        seq = line.strip().replace("T", "U")
                        s_idx = seq.find(FORWARD_PRIMER)
                        if s_idx != -1:
                            start = s_idx + len(FORWARD_PRIMER)
                            e_idx = seq.find(REVERSE_PRIMER, start)
                            if e_idx != -1 and e_idx - start == SEQ_LEN:
                                r_counts[seq[start:e_idx]] += 1
        return r_counts

    counts_prev, counts_final = parse_round_data(prev_round), parse_round_data(final_round)
    total_prev, total_final = sum(counts_prev.values()), sum(counts_final.values())
    if total_prev == 0 or total_final == 0:
        raise ValueError("リードカウントが0のラウンドがあります。")

    experimental_data = []
    common_seqs = set(counts_prev.keys()) & set(counts_final.keys())
    for seq in common_seqs:
        if counts_prev[seq] >= min_count_prev and counts_final[seq] >= min_count_final:
            if seq in train_seqs or seq in test_seqs:
                split_label = "Test" if seq in test_seqs else "Train"
                experimental_data.append(
                    {
                        "sequence": seq,
                        "readcount": counts_final[seq],
                        "enrichment": (counts_final[seq] / total_final)
                        / (counts_prev[seq] / total_prev),
                        "split": split_label,
                    }
                )
    df_exp = pd.DataFrame(experimental_data)
    print(f"  -> 閾値とsplit情報を満たす {len(df_exp)} 件を抽出完了。")
    return df_exp


# ====================================================================
# <<< 変更点: 相関係数にp値を追加 >>>
# ====================================================================
def plot_correlation(
    df_merged: pd.DataFrame,
    energy_col: str,
    exp_data_col: str,
    y_label: str,
    title: str,
    output_path: Path,
):
    print(f"相関プロットを作成中: {output_path.name}")
    df_plot = df_merged.dropna(subset=[energy_col, exp_data_col]).copy()
    df_plot[exp_data_col] = np.log10(df_plot[exp_data_col].clip(lower=1e-9))
    df_plot = df_plot[np.isfinite(df_plot[energy_col]) & np.isfinite(df_plot[exp_data_col])]
    if df_plot.empty:
        print(f"警告: {output_path.name} のプロット対象データがありません。")
        return

    df_train = df_plot[df_plot["split"] == "Train"]
    df_test = df_plot[df_plot["split"] == "Test"]

    fig, ax = plt.subplots(figsize=(10, 8))

    def format_p_value(p):
        return f"p={p:.2e}" if p < 0.001 else f"p={p:.3f}"

    stats_text = []
    datasets = [("Train", df_train, "#0077BB", "o"), ("Test", df_test, "#EE7733", "s")]

    for name, df_sub, color, marker in datasets:
        if len(df_sub) < 2:
            continue

        ax.scatter(
            df_sub[energy_col],
            df_sub[exp_data_col],
            alpha=0.6,
            s=30,
            label=f"{name} Data ({len(df_sub)})",
            color=color,
            marker=marker,
            edgecolors="k",
            linewidths=0.5,
        )

        p_r, p_p = pearsonr(df_sub[energy_col], df_sub[exp_data_col])
        s_rho, s_p = spearmanr(df_sub[energy_col], df_sub[exp_data_col])
        stats_text.append(
            f"--- {name} ---\nPearson r: {p_r:.3f} ({format_p_value(p_p)})\nSpearman ρ: {s_rho:.3f} ({format_p_value(s_p)})"
        )

        m, b = np.polyfit(df_sub[energy_col], df_sub[exp_data_col], 1)
        x_vals = np.array(df_sub[energy_col].agg(["min", "max"]))
        ax.plot(
            x_vals,
            m * x_vals + b,
            color=color,
            linestyle="--",
            linewidth=2,
            label=f"Fit ({name})",
        )

    ax.set_xlabel(f"Learned Energy ({energy_col})", fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_title(title, fontsize=16, pad=20)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.7)

    ax.text(
        0.03,
        0.97,
        "\n".join(stats_text),
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", fc="aliceblue", alpha=0.8),
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"✅ プロットが正常に保存されました: {output_path}")


# ====================================================================
# main関数
# ====================================================================
def main():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用デバイス: {device}")

        # hEのみを抽出（Gは使わないため）
        match = re.search(r"_hE(\d+)", str(CKPT_DIR))
        if not match:
            raise ValueError("Checkpoint directory name must contain _hE... pattern.")
        h_e = int(match.group(1)) * SEQ_LEN
        print(f"[INFO] Auto-detected hidden units: H_E={h_e}")

        train_seqs, test_seqs = load_split_info(SPLIT_JSON)
        df_exp_data = calculate_experimental_data(
            FASTQ_DATA_DIR,
            FINAL_ROUND,
            PREV_ROUND,
            MIN_READ_COUNT_PREV,
            MIN_READ_COUNT_FINAL,
            train_seqs,
            test_seqs,
        )
        sequences_to_process = df_exp_data["sequence"].tolist()
        if not sequences_to_process:
            raise ValueError("プロット対象の配列がありませんでした。")

        model = load_rbm_model(CKPT_PATH, VISIBLE_UNITS, h_e, device)
        df_energies = calculate_energies(sequences_to_process, model, device)

        df_merged = pd.merge(df_energies, df_exp_data, on="sequence", how="inner")

        OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

        y_rc_label = f"Log₁₀(Read Count R{FINAL_ROUND})"
        y_en_label = f"Log₁₀(Enrichment R{FINAL_ROUND}/R{PREV_ROUND})"

        # <<< 変更点: ファイル名にラウンド情報とフィルタ情報を追加 >>>
        file_tag = f"R{PREV_ROUND}-{FINAL_ROUND}_FiltP{MIN_READ_COUNT_PREV}F{MIN_READ_COUNT_FINAL}"

        # ReLU Energyのプロット (2枚)
        plot_correlation(
            df_merged,
            "energy",
            "readcount",
            y_rc_label,
            "ReLU Energy vs. Read Count",
            OUTPUT_DIR / f"corr_relu_vs_rc_ep{EPOCH}_{file_tag}.png",
        )
        plot_correlation(
            df_merged,
            "energy",
            "enrichment",
            y_en_label,
            "ReLU Energy vs. Enrichment",
            OUTPUT_DIR / f"corr_relu_vs_en_ep{EPOCH}_{file_tag}.png",
        )

    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
        print(f"\nエラーが発生しました: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
