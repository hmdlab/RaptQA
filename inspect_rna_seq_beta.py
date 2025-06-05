#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inspect_rna_seq_beta.py
=======================
SELEX 多ラウンド CSV を RnaSeqBetaDataset で読み込み，
バイオインフォマティクス的に必須と思われる統計とプロットを一括で生成する。

【出力物（data_dir 直下）】
- round_stats.csv             : ラウンド別・全体の主要統計まとめ
- bar_topN_R###.png           : 各ラウンド上位 N 配列の棒グラフ
- bar_topN_ALL.png            : 全体上位 N 配列の棒グラフ
- hist_reads_R###.png         : 各ラウンド read_counts 分布（対数軸）
- hist_reads_ALL.png          : 全体 read_counts 分布
- pwm_heatmap_R###.png        : 各ラウンド read_counts 重み付き PWM ヒートマップ
- pwm_heatmap_ALL.png         : 全シーケンス read_counts 重み付き PWM ヒートマップ
- reads_vs_round.png          : ラウンドごとの total_reads 推移

依存:
    numpy, pandas, matplotlib
    selex_rbm_core (RnaSeqBetaDataset を含む自作パッケージ)

実行:
    python inspect_rna_seq_beta.py
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from selex_rbm_core import RnaSeqBetaDataset

# ---------- ハードコーディング設定 ---------------------------------
DATA_DIR = Path("./rna_csv")  # CSV 群を置いたフォルダ
# DATA_DIR = Path("./rna_csv_log")  # CSV 群を置いたフォルダ
# DATA_DIR = Path("./RAPT20/")  # CSV 群を置いたフォルダ
# DATA_DIR = Path("./RAPT20_log/")  # CSV 群を置いたフォルダ
TOP_N = 100  # 上位配列を何本出すか
# --------------------------------------------------------------------

NUCS = ["A", "U", "C", "G"]


# --------------------------------------------------------------------
#  基本集計関数
# --------------------------------------------------------------------
def pwm_weighted(seq_info: List[Tuple[str, float]]) -> np.ndarray:
    """
    read_counts で重み付けした PWM 行列 (L, 4) を返す。
    列順は [A, U, C, G]。
    """
    if not seq_info:
        return np.empty((0, 4), dtype=float)

    L = len(seq_info[0][0])
    pwm = np.zeros((L, 4), dtype=float)
    total = 0.0

    for seq, rc in seq_info:
        total += rc
        for i, nuc in enumerate(seq):
            if nuc in NUCS:
                pwm[i, NUCS.index(nuc)] += rc

    return pwm / total if total else pwm


def summarize_round(seq_info: List[Tuple[str, float]], top_n: int = 10) -> Dict:
    """(sequence, read_counts) 一覧を統計辞書へ変換。"""
    if not seq_info:
        return {
            "seq_count": 0,
            "unique_seq_count": 0,
            "total_reads": 0.0,
            "reads_per_seq_mean": 0.0,
            "reads_per_seq_median": 0.0,
            "top_n_seqs": [],
            "pwm": np.empty((0, 4)),
        }

    # 基本統計
    seqs, reads = zip(*seq_info)
    reads_arr = np.asarray(reads, dtype=float)

    # read_counts 合計で上位判定
    rc_sum: Dict[str, float] = defaultdict(float)
    for s, rc in seq_info:
        rc_sum[s] += rc
    top_n_seqs = sorted(rc_sum.items(), key=lambda x: x[1], reverse=True)[:top_n]

    stats = {
        "seq_count": len(seqs),
        "unique_seq_count": len(rc_sum),
        "total_reads": float(reads_arr.sum()),
        "reads_per_seq_mean": float(reads_arr.mean()),
        "reads_per_seq_median": float(np.median(reads_arr)),
        "top_n_seqs": top_n_seqs,
        "pwm": pwm_weighted(seq_info),
    }
    return stats


# --------------------------------------------------------------------
#  プロット関数
# --------------------------------------------------------------------
def barplot_top_seqs(
    round_label: str, top_items: List[Tuple[str, float]], out_dir: Path
) -> None:
    """read_counts 上位配列の棒グラフを保存。"""
    if not top_items:
        return

    seqs, counts = zip(*top_items)
    n = len(counts)
    max_len = max(len(s) for s in seqs)

    # 動的レイアウト
    fig_width = min(15.0, n * 0.10)
    fig_height = 4.0
    fontsize = 3 if max_len > 40 else 4 if max_len > 30 else 5
    bottom_margin = min(0.15 + max_len / 120, 0.85)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.bar(range(n), counts, width=0.6, color="steelblue")

    ax.set_xticks(range(n))
    ax.set_xticklabels(seqs, rotation=90, ha="center", fontsize=fontsize)
    ax.set_ylabel("Read counts")
    ax.set_title(f"Top {n} sequences – {round_label}")

    fig.subplots_adjust(bottom=bottom_margin, left=0.07, right=0.98, top=0.92)
    fig.savefig(out_dir / f"bar_top{n}_{round_label}.png", dpi=300)
    plt.close(fig)


def hist_reads(reads: List[float], round_label: str, out_dir: Path) -> None:
    """read_counts 分布ヒストグラム（対数目盛・ラベル 1,10,100…）。"""
    if not reads:
        return

    reads_arr = np.asarray(reads, dtype=float)
    min_exp = int(np.floor(np.log10(reads_arr.min()))) if reads_arr.min() > 0 else 0
    max_exp = int(np.ceil(np.log10(reads_arr.max())))
    bins = np.logspace(min_exp, max_exp, num=(max_exp - min_exp) * 5 + 1, base=10)

    fig, ax = plt.subplots()
    ax.hist(reads_arr, bins=bins, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("read_counts (log scale)")
    ax.set_ylabel("frequency")
    ax.set_title(f"Read-count distribution – {round_label}")

    tick_vals = [10**n for n in range(min_exp, max_exp + 1)]
    tick_labels = [
        f"{int(v):d}" if abs(v - round(v)) < 1e-9 else f"{v:g}" for v in tick_vals
    ]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(tick_labels)

    fig.tight_layout()
    fig.savefig(out_dir / f"hist_reads_{round_label}.png", dpi=300)
    plt.close(fig)


def heatmap_pwm(pwm: np.ndarray, title: str, out_path: Path) -> None:
    """PWM ヒートマップを保存。"""
    if pwm.size == 0:
        return
    fig, ax = plt.subplots()
    im = ax.imshow(pwm.T, aspect="auto", origin="lower")
    ax.set_yticks(range(4))
    ax.set_yticklabels(NUCS)
    ax.set_xlabel("position")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="frequency")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_total_reads(rounds: List[int], totals: List[float], out_path: Path) -> None:
    """ラウンド別 total_reads 推移。"""
    fig, ax = plt.subplots()
    ax.plot(rounds, totals, marker="o")
    ax.set_xlabel("Round")
    ax.set_ylabel("Total read_counts")
    ax.set_title("Total reads per round")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------
#  CSV 出力
# --------------------------------------------------------------------
def save_round_csv(round_id: str, stats: Dict, out_dir: Path) -> None:
    out_path = out_dir / "round_stats.csv"
    header = [
        "round",
        "seq_count",
        "unique_seq_count",
        "total_reads",
        "reads_per_seq_mean",
        "reads_per_seq_median",
    ]
    row = [
        round_id,
        stats["seq_count"],
        stats["unique_seq_count"],
        stats["total_reads"],
        stats["reads_per_seq_mean"],
        stats["reads_per_seq_median"],
    ]
    write_header = not out_path.exists()
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow(row)


# --------------------------------------------------------------------
#  メイン処理
# --------------------------------------------------------------------
def main() -> None:
    data_dir: Path = DATA_DIR
    top_n: int = TOP_N

    if not data_dir.exists():
        raise FileNotFoundError(f"{data_dir} does not exist.")

    ds = RnaSeqBetaDataset(str(data_dir))
    rounds = ds.get_rounds_sorted()

    # ラウンド → (sequence, read_counts) 一覧
    round_map: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
    for _, bidx, rc, seq in (ds.get_full_record(i) for i in range(len(ds))):
        round_num = rounds[bidx]
        round_map[round_num].append((seq, rc))

    out_dir = data_dir
    total_reads_per_round = []

    # ラウンド別
    for r in rounds:
        stats = summarize_round(round_map[r], top_n)
        save_round_csv(f"R{r}", stats, out_dir)

        barplot_top_seqs(f"R{r}", stats["top_n_seqs"], out_dir)
        hist_reads([rc for _, rc in round_map[r]], f"R{r}", out_dir)
        heatmap_pwm(
            stats["pwm"], f"PWM heatmap – R{r}", out_dir / f"pwm_heatmap_R{r}.png"
        )

        total_reads_per_round.append(stats["total_reads"])

    # 全体
    all_seq_rc = [pair for lst in round_map.values() for pair in lst]
    stats_all = summarize_round(all_seq_rc, top_n)

    save_round_csv("ALL", stats_all, out_dir)
    barplot_top_seqs("ALL", stats_all["top_n_seqs"], out_dir)
    hist_reads([rc for _, rc in all_seq_rc], "ALL", out_dir)
    heatmap_pwm(stats_all["pwm"], "PWM heatmap – ALL", out_dir / "pwm_heatmap_ALL.png")

    # total_reads 推移
    plot_total_reads(rounds, total_reads_per_round, out_dir / "reads_vs_round.png")

    print("[INFO] Finished. すべての統計とプロットを data_dir に保存しました。")


if __name__ == "__main__":
    main()
