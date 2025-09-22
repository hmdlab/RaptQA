#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_rbm_metrics.py ― RBM メトリクス可視化ユーティリティ（点プロット＋LaTeX表）

変更点（2025-09-11 Final v5）:
- <<< 修正点 >>> NameError: name '_df_to_latex_file' is not defined エラーを修正。
  省略されていたヘルパー関数 `_df_to_latex_file`, `_mono_seq`, `scatter_series` の定義を復活。
- <<< 修正点 >>> 全てのグラフからタイトルを削除し、軸ラベルを指示通りに統一。
- <<< 修正点 >>> violinplotのFutureWarningを解消するため、推奨される記述法に変更。

Usage
-----
$ python plot_rbm_metrics.py
"""

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import LogNorm
from tqdm import tqdm

from selex_rbm import RnaSeqBetaDataset

# (ハードコーディング設定、モデル定義、計算ロジックは変更なし)
# ========================================
# ハードコーディング設定
# ========================================
CHECKPOINT_DIR = Path(
    "./RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
)
PLOT_CONFIG = {
    "csv_file_path": CHECKPOINT_DIR
    / "ep199999_k1000_wc2.5_mh0_to10000_ns1000/qubo_solutions_20250805_173221.csv",
    "checkpoint_path": CHECKPOINT_DIR / "checkpoint_epoch_199999.pth",
    "data_dir": Path("./RAPT3/"),
    "seq_length": 40,
    "alphabet_size": 4,
    "n_hid_e": 4 * 40,
    "initial_round": 3,
    "final_round": 6,
    "num_random_seqs": 1000,
    "batch_size": 1024,
}

# ========================================
# モデル定義と計算ロジック
# ========================================
ALPHABET_MAP = {n: i for i, n in enumerate("ACGU")}
VISIBLE_UNITS = PLOT_CONFIG["seq_length"] * PLOT_CONFIG["alphabet_size"]


class FitnessRBM(nn.Module):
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


def load_rbm_model(
    ckpt_path: Path, n_vis: int, n_hid: int, device: torch.device
) -> FitnessRBM:
    print(f"モデルのチェックポイントを読み込み中: {ckpt_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"チェックポイントファイルが見つかりません: {ckpt_path}"
        )
    model = FitnessRBM(n_vis, n_hid).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model_sd = model.state_dict()
    model_sd["W"].copy_(state_dict["W"].reshape(n_vis, n_hid))
    model_sd["b_v"].copy_(state_dict["b_v"].flatten())
    model_sd["b_h"].copy_(state_dict["b_h"])
    model.load_state_dict(model_sd)
    model.eval()
    print("✅ モデルの読み込みが完了しました。")
    return model


def seq_to_onehot(seq: str) -> torch.Tensor:
    one_hot = torch.zeros(VISIBLE_UNITS, dtype=torch.float32)
    for i, nucleotide in enumerate(seq.upper()):
        if nucleotide in ALPHABET_MAP:
            one_hot[i * PLOT_CONFIG["alphabet_size"] + ALPHABET_MAP[nucleotide]] = 1.0
    return one_hot


def calculate_energies(
    sequences: List[str], model: FitnessRBM, device: torch.device
) -> np.ndarray:
    if not sequences:
        return np.array([])
    print(f"{len(sequences)} 件の配列についてエネルギーを計算中...")
    model.eval()
    energies = []
    with torch.no_grad():
        for i in tqdm(
            range(0, len(sequences), PLOT_CONFIG["batch_size"]),
            desc="  - エネルギー計算中",
        ):
            batch_seqs = sequences[i : i + PLOT_CONFIG["batch_size"]]
            v_batch = torch.stack([seq_to_onehot(s) for s in batch_seqs]).to(device)
            energies.extend(model.energy(v_batch).cpu().numpy())
    return np.array(energies)


def _get_all_sequences_by_round(dataset: RnaSeqBetaDataset) -> Dict[int, List[str]]:
    print("HT-SELEXデータセットからラウンド毎の配列を抽出中...")
    round_map = defaultdict(list)
    bidx_to_round_num = dataset.get_rounds_sorted()
    for i in tqdm(range(len(dataset)), desc="  - データセット走査中"):
        _, bidx, _, seq_or_id = dataset.get_full_record(i)
        seq = dataset.id_to_seq[seq_or_id] if isinstance(seq_or_id, int) else seq_or_id
        round_num = bidx_to_round_num[bidx]
        round_map[round_num].append(seq)
    for r in round_map:
        round_map[r] = list(set(round_map[r]))
        print(f"  - Round {r}: {len(round_map[r])} unique sequences found.")
    return round_map


# ========================================
# グラフ生成関数
# ========================================
def plot_energy_log_histogram(
    data_df: pd.DataFrame, best_known_energy: float, output_path: Path
) -> None:
    print(f"📈 ログスケールヒストグラムを生成中: {output_path.name}")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    cat_final = f"Final Round (R{PLOT_CONFIG['final_round']})"
    cat_initial = f"Initial Round (R{PLOT_CONFIG['initial_round']})"
    cat_generated = "RaptQA-generated"
    cat_random = "Random"
    palette = {
        cat_generated: "blue",
        cat_final: "gray",
        cat_initial: "orange",
        cat_random: "green",
    }
    hue_order = [cat_generated, cat_final, cat_initial, cat_random]
    p_low, p_high = np.percentile(data_df["Energy"], [1, 99.5])
    bins = np.linspace(p_low, p_high, 60)
    main_df = data_df[data_df["Category"].isin([cat_generated, cat_final])]
    sns.histplot(
        data=main_df,
        x="Energy",
        hue="Category",
        hue_order=hue_order,
        palette=palette,
        bins=bins,
        multiple="layer",
        alpha=0.6,
        element="step",
        fill=True,
        ax=ax,
    )
    ref_df = data_df[data_df["Category"].isin([cat_initial, cat_random])]
    sns.histplot(
        data=ref_df,
        x="Energy",
        hue="Category",
        hue_order=hue_order,
        palette=palette,
        bins=bins,
        element="step",
        fill=False,
        linewidth=2,
        linestyle="--",
        ax=ax,
    )
    ax.axvline(
        best_known_energy,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Best in R{PLOT_CONFIG['final_round']} Data",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Energy (E(s))", fontsize=12)
    ax.set_ylabel(
        "Frequency (Log Scale)", fontsize=12
    )  # <<< 修正: ラベル & タイトル削除
    handles, labels = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([0], [0], color="black", linestyle=":", linewidth=2))
    labels.append(f"Best in R{PLOT_CONFIG['final_round']} Data")
    ax.legend(handles=handles, labels=labels, title="Category")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_energy_violins(data_df: pd.DataFrame, output_path: Path) -> None:
    print(f"🎻 ヴァイオリンプロットを生成中: {output_path.name}")
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 7))
    category_order = [
        "Random",
        f"Initial Round (R{PLOT_CONFIG['initial_round']})",
        f"Final Round (R{PLOT_CONFIG['final_round']})",
        "RaptQA-generated",
    ]
    # <<< 修正: FutureWarningを解消 >>>
    sns.violinplot(
        data=data_df,
        x="Category",
        y="Energy",
        hue="Category",
        order=category_order,
        palette=["lightgray", "orange", "gray", "blue"],
        inner="quart",
        cut=0,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Sequence Category", fontsize=12)
    ax.set_ylabel("Energy (E(s))", fontsize=12)
    ax.tick_params(axis="x", rotation=15)  # <<< 修正: ラベル & タイトル削除
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_energy_ridgelines(data_df: pd.DataFrame, output_path: Path) -> None:
    print(f"🏞️ リッジラインプロットを生成中: {output_path.name}")
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})
    category_order = [
        "RaptQA-generated",
        f"Final Round (R{PLOT_CONFIG['final_round']})",
        f"Initial Round (R{PLOT_CONFIG['initial_round']})",
        "Random",
    ]
    data_df["Category"] = pd.Categorical(
        data_df["Category"], categories=category_order, ordered=True
    )
    data_df.sort_values("Category", inplace=True)
    pal = sns.cubehelix_palette(len(category_order), rot=-0.25, light=0.7)
    g = sns.FacetGrid(
        data_df, row="Category", hue="Category", aspect=9, height=1.5, palette=pal
    )
    g.map(
        sns.kdeplot,
        "Energy",
        bw_adjust=0.5,
        clip_on=False,
        fill=True,
        alpha=1,
        linewidth=1.5,
    )
    g.map(sns.kdeplot, "Energy", bw_adjust=0.5, clip_on=False, color="w", lw=2)
    g.map(plt.axhline, y=0, lw=2, clip_on=False)

    def label(x, color, label):
        ax = plt.gca()
        ax.text(
            0,
            0.2,
            label,
            fontweight="bold",
            color=color,
            ha="left",
            va="center",
            transform=ax.transAxes,
        )

    g.map(label, "Energy")
    g.fig.subplots_adjust(hspace=-0.5)
    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)
    # <<< 修正: タイトル削除 >>>
    g.fig.savefig(output_path, dpi=300)
    plt.close(g.fig)


def plot_energy_vs_novelty_2dhist(df: pd.DataFrame, output_path: Path) -> None:
    print(f"📊 2Dヒストグラムを生成中: {output_path.name}")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    h = ax.hist2d(
        df["Novelty"], df["Energy"], bins=(20, 30), cmap="plasma", norm=LogNorm()
    )
    fig.colorbar(h[3], ax=ax, label="Count (Log Scale)")
    # <<< 修正: ラベル変更 & タイトル削除 >>>
    ax.set_xlabel("Levenshtein Distance to Nearest Training Sequence", fontsize=12)
    ax.set_ylabel("Energy (E(s))", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_energy_vs_novelty_kde(df: pd.DataFrame, output_path: Path) -> None:
    print(f"🎨 2D KDEプロットを生成中: {output_path.name}")
    plt.style.use("seaborn-v0_8-whitegrid")
    g = sns.jointplot(
        data=df,
        x="Novelty",
        y="Energy",
        kind="kde",
        fill=True,
        thresh=0.05,
        cmap="viridis",
        height=7,
    )
    # <<< 修正: ラベル変更 & タイトル削除 >>>
    g.set_axis_labels(
        "Levenshtein Distance to Nearest Training Sequence",
        "Energy (E(s))",
        fontsize=12,
    )
    g.fig.tight_layout()
    g.fig.savefig(output_path, dpi=300)
    plt.close(g.fig)


def plot_energy_vs_novelty_hexbin(df: pd.DataFrame, output_path: Path) -> None:
    print(f"💠 Hexbinプロットを生成中: {output_path.name}")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    hb = ax.hexbin(
        df["Novelty"], df["Energy"], gridsize=25, cmap="inferno", norm=LogNorm()
    )
    fig.colorbar(hb, ax=ax, label="Count (Log Scale)")
    # <<< 修正: ラベル変更 & タイトル削除 >>>
    ax.set_xlabel("Levenshtein Distance to Nearest Training Sequence", fontsize=12)
    ax.set_ylabel("Energy (E(s))", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ========================================
# <<< 修正 >>> 削除されていたヘルパー関数を復活
# ========================================
def read_metrics(csv_path: Path) -> Dict[str, "pd.Series"]:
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
        raise KeyError(f"必要行 {err} が見つかりません。") from err


def _mono_seq(s: str) -> str:
    s = str(s).strip()
    return rf"\texttt{{\seqsplit{{{s}}}}}"


def _df_to_latex_file(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    if df.empty:
        return
    df_to_render = df.rename(
        columns={
            "dist1": "Levenshtein Distance",
            "objective": "Energy",
            "sequence": "Sequence",
        }
    ).copy()
    if "Sequence" in df_to_render.columns:
        df_to_render["Sequence"] = df_to_render["Sequence"].map(_mono_seq)
    if "Energy" in df_to_render.columns:
        df_to_render["Energy"] = pd.to_numeric(
            df_to_render["Energy"], errors="coerce"
        ).map(lambda x: f"{x:.4f}" if pd.notnull(x) else "NA")
    df_to_render = df_to_render.reset_index(drop=False).rename(
        columns={"index": "Energy Rank"}
    )
    tex_str = df_to_render.to_latex(
        index=False,
        escape=False,
        column_format="r|p{8cm}|r|r",
        caption=caption,
        label=f"tab:{output_path.stem}",
    )
    output_path.write_text(tex_str, encoding="utf-8")


def create_latex_tables(csv_path: Path) -> List[Path]:
    df_raw = pd.read_csv(csv_path, header=None, index_col=0)
    df_raw.index = df_raw.index.str.strip()
    required_rows = ["sequence", "dist1", "objective"]
    if missing := [r for r in required_rows if r not in df_raw.index]:
        raise KeyError(f"{missing} が CSV に存在しません。")
    df_T = df_raw.loc[required_rows].T
    df_T["dist1"] = pd.to_numeric(df_T["dist1"], errors="coerce")
    df_T["objective"] = pd.to_numeric(df_T["objective"], errors="coerce")
    generated_files: List[Path] = []
    stem = csv_path.with_suffix("")
    path1 = stem.with_name(f"{stem.name}_top50_all.tex")
    _df_to_latex_file(df_T.head(50), path1, "Top 50 Sequences by Energy")
    generated_files.append(path1)
    return generated_files


def scatter_series(x, y, xlabel, ylabel, output_path, ylim=None, marker_size=10):
    plt.figure(figsize=(6, 3))
    plt.scatter(x, y, s=marker_size, marker="o", linewidths=0, alpha=0.7)
    plt.xlabel(xlabel)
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
    csv_path: Path = PLOT_CONFIG["csv_file_path"]
    if not csv_path.exists():
        print(f"エラー: 指定されたCSVファイルが存在しません: {csv_path}")
        return

    metrics = read_metrics(csv_path)
    stem = csv_path.with_suffix("")

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用デバイス: {device}")
        model = load_rbm_model(
            PLOT_CONFIG["checkpoint_path"],
            VISIBLE_UNITS,
            PLOT_CONFIG["n_hid_e"],
            device,
        )
        generated_energies = metrics["objective"].values
        dataset = RnaSeqBetaDataset(str(PLOT_CONFIG["data_dir"]))
        round_sequences_map = _get_all_sequences_by_round(dataset)
        initial_round_seqs = round_sequences_map.get(PLOT_CONFIG["initial_round"], [])
        final_round_seqs = round_sequences_map.get(PLOT_CONFIG["final_round"], [])
        if not initial_round_seqs or not final_round_seqs:
            raise ValueError("指定されたラウンドの配列データが見つかりませんでした。")
        random_seqs = [
            "".join(
                random.choices(list(ALPHABET_MAP.keys()), k=PLOT_CONFIG["seq_length"])
            )
            for _ in range(PLOT_CONFIG["num_random_seqs"])
        ]
        final_round_energies = calculate_energies(final_round_seqs, model, device)
        initial_round_energies = calculate_energies(initial_round_seqs, model, device)
        random_energies = calculate_energies(random_seqs, model, device)
        best_known_energy = (
            np.min(final_round_energies) if final_round_energies.size > 0 else 0
        )
        df_list = [
            pd.DataFrame(
                {"Energy": generated_energies, "Category": "RaptQA-generated"}
            ),
            pd.DataFrame(
                {
                    "Energy": final_round_energies,
                    "Category": f"Final Round (R{PLOT_CONFIG['final_round']})",
                }
            ),
            pd.DataFrame(
                {
                    "Energy": initial_round_energies,
                    "Category": f"Initial Round (R{PLOT_CONFIG['initial_round']})",
                }
            ),
            pd.DataFrame({"Energy": random_energies, "Category": "Random"}),
        ]
        data_df_dist = pd.concat(df_list, ignore_index=True)

        plot_energy_log_histogram(
            data_df_dist,
            best_known_energy,
            stem.parent / f"{stem.name}_energy_histogram_log.png",
        )
        plot_energy_violins(
            data_df_dist, stem.parent / f"{stem.name}_energy_violins.png"
        )
        plot_energy_ridgelines(
            data_df_dist, stem.parent / f"{stem.name}_energy_ridgelines.png"
        )
    except Exception as e:
        import traceback

        print(f"⚠️ エネルギー分布比較グラフの生成中にエラーが発生しました。理由: {e}")
        traceback.print_exc()

    try:
        df_novelty_quality = pd.DataFrame(
            {"Novelty": metrics["dist1"], "Energy": metrics["objective"]}
        ).dropna()
        plot_energy_vs_novelty_2dhist(
            df_novelty_quality,
            stem.parent / f"{stem.name}_novelty_vs_energy_2dhist.png",
        )
        plot_energy_vs_novelty_kde(
            df_novelty_quality, stem.parent / f"{stem.name}_novelty_vs_energy_kde.png"
        )
        plot_energy_vs_novelty_hexbin(
            df_novelty_quality,
            stem.parent / f"{stem.name}_novelty_vs_energy_hexbin.png",
        )
    except Exception as e:
        import traceback

        print(f"⚠️ 新規性vs品質グラフの生成中にエラーが発生しました。理由: {e}")
        traceback.print_exc()

    print("\n元の散布図とLaTeXテーブルを生成中...")
    scatter_series(
        range(1, len(metrics["objective"]) + 1),
        metrics["objective"],
        "Sequence Rank (by Energy)",
        "Energy (E(s))",
        stem.parent / f"{stem.name}_objective.png",
    )
    tex_paths = create_latex_tables(csv_path)
    print("✅ すべてのグラフと LaTeX テーブルを保存しました。")


if __name__ == "__main__":
    main()
