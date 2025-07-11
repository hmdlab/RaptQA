#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_rbm_metrics.py  ―  RBM メトリクス可視化ユーティリティ（点プロット＋LaTeX表）

Usage
-----
$ python plot_rbm_metrics.py path/to/metrics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


# ========================================
# データ読み込み
# ========================================
def read_metrics(csv_path: Path) -> Dict[str, "pd.Series"]:
    """CSV から必要行を抽出し float で返す。"""
    df = pd.read_csv(csv_path, header=None, index_col=0)
    df.index = df.index.str.strip()

    try:
        return {
            "objective": df.loc["objective"].astype(float),
            "h_on": df.loc["h_on"].astype(float),
            "dist1": df.loc["dist1"].astype(float),
            "orig_rank1": df.loc["orig_rank1"].astype(float),
        }
    except KeyError as err:
        raise KeyError(
            f"必要行 {err} が見つかりません。CSV フォーマットを確認してください。"
        ) from err


# ========================================
# LaTeX テーブル生成
# ========================================
def create_latex_table(
    csv_path: Path,
    n_cols: int = 10,
    rows: tuple[str, ...] = ("sequence", "dist1", "orig_rank1"),
) -> Path:
    """
    sequence・dist1・orig_rank1 行の左から n_cols 列を抜き取り、
    転置して LaTeX テーブルを保存する。

    Returns
    -------
    Path
        生成された .tex ファイルのパス
    """
    df = pd.read_csv(csv_path, header=None, index_col=0)
    df.index = df.index.str.strip()

    missing = [r for r in rows if r not in df.index]
    if missing:
        raise KeyError(f"{missing} が CSV に存在しません。")

    sub_df = df.loc[list(rows)].iloc[:, :n_cols]
    transposed = sub_df.T.reset_index(names="idx")
    transposed.columns = ["idx", *rows]

    tex_str = transposed.to_latex(
        index=False,
        escape=True,  # sequence の ACGU 文字列をそのまま出力
        column_format="r|p{8cm}|r|r",  # sequence 列だけ幅固定
    )

    out_path = csv_path.with_suffix(".tex")
    out_path.write_text(tex_str, encoding="utf-8")
    return out_path


# ========================================
# グラフ描画
# ========================================
def scatter_series(
    y: "pd.Series",
    ylabel: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
    marker_size: int = 10,
) -> None:
    """単一系列を散布図として保存。"""
    plt.figure(figsize=(6, 3))
    x = range(1, len(y) + 1)

    plt.scatter(x, y, s=marker_size, marker="o", linewidths=0, alpha=0.7)
    plt.xlabel("Sample index")
    plt.ylabel(ylabel)
    if ylim:
        plt.ylim(*ylim)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ========================================
# メイン
# ========================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot RBM metrics and export LaTeX table."
    )
    parser.add_argument("csv_file", type=Path, help="Path to the metrics CSV file.")
    args = parser.parse_args()

    csv_path: Path = args.csv_file.expanduser().resolve()
    if not csv_path.exists():
        parser.error(f"{csv_path} が存在しません。")

    # ---- グラフ描画 ----
    metrics = read_metrics(csv_path)
    stem = csv_path.with_suffix("")

    scatter_series(
        metrics["objective"],
        ylabel="E(s)",
        output_path=stem.parent / f"{stem.name}_objective.png",
    )
    scatter_series(
        metrics["h_on"],
        ylabel="Active hidden units",
        output_path=stem.parent / f"{stem.name}_h_on.png",
    )
    scatter_series(
        metrics["dist1"],
        ylabel="Hamming distance to nearest original sequence",
        output_path=stem.parent / f"{stem.name}_dist1.png",
    )
    scatter_series(
        metrics["orig_rank1"],
        ylabel="Rank of nearest original sequence",
        output_path=stem.parent / f"{stem.name}_orig_rank1.png",
    )
    scatter_series(
        metrics["orig_rank1"],
        ylabel="Rank of nearest original sequence",
        output_path=stem.parent / f"{stem.name}_orig_rank1_top500.png",
        ylim=(0, 500),
    )

    # ---- LaTeX テーブル生成 ----
    tex_path = create_latex_table(csv_path, n_cols=30)
    print("✅ すべてのグラフと LaTeX テーブルを保存しました。")
    print(f"└─ LaTeX table: {tex_path.relative_to(stem.parent)}")


if __name__ == "__main__":
    main()
