#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_selex_rbm.py
=================
SELEX 用 Potts型 RBM (SingleBetaRBM / BetaPottsRBM) の性能評価スクリプト
2025-04-24 版
---------------------------------------------------------------
* Top-N テスト配列について
  - 再構成誤差 / neg_logPL の平均値を算出
  - Pearson / Spearman 相関
  - Potts – Single の差分で
      ‣ Shapiro-Wilk 正規性検定
      ‣ 対応あり t 検定 + Cohen‘s d_z
      ‣ Wilcoxon 符号付順位検定 + rank-biserial r
      ‣ Potts が優れた数 (neg_logPL が小さい件数)
  - 差分のヒストグラム & QQ プロット (bin=50)
* 大量サンプリング (10 000) でユニーク比率と Overlap@N
* すべての数値／メッセージを
    ‣ コンソールへ表示
    ‣ RESULT_DIR/evaluation_summary.txt に保存
---------------------------------------------------------------
依存:
  - selex_rbm_core.py (同ディレクトリ)
  - numpy  torch  matplotlib  scipy
実行:
  $ python eval_selex_rbm.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Sequence

import matplotlib
import numpy as np
import torch
from scipy.stats import (pearsonr, probplot, shapiro, spearmanr, ttest_rel,
                         wilcoxon)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# -------------------------------------------------------------------------
#   既存 RBM 実装
# -------------------------------------------------------------------------
from selex_rbm_core import RnaSeqBetaDataset  # noqa: E402
from selex_rbm_core import (BetaPottsRBM, SingleBetaRBM,
                            compute_pseudo_likelihood_incr,
                            compute_pseudo_likelihood_incr_single,
                            onehot_to_rna_seq, pick_free_gpu,
                            reconstruction_error, reconstruction_error_single,
                            sample_from_rbm, sample_from_single_rbm)

# ----------------------- ユーザが触るパラメータ -----------------------
DATA_DIR = Path("./rna_csv_log")  # CSV & split_info.json
CKPT_DIR = DATA_DIR / Path(
    # "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_2000_cd_2_usePCD_True_NHU_4"
    "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
)

CKPT_DIR_SINGLE = DATA_DIR / Path(
    "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_2000_cd_2_usePCD_True_NHU_4"
    # "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
)

# DATA_DIR = Path("./toy_data_10")  # CSV & split_info.json
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_500_epochsPre_500_cd_2_usePCD_True_NHU_4"
# )
# CKPT_DIR_SINGLE = CKPT_DIR
EPOCH: int = 5000  # 読み込む checkpoint
TOP_N: int = 300  # 評価対象
MAX_N: int = 300  # Overlap@N
NUM_SAMPLES: int = 10_000  # サンプリング数
BURN_IN: int = 50
SEED: int = 1234

m = re.search(r"NHU_(\d+)$", str(CKPT_DIR))
if not m:
    raise ValueError(f"CKPT_DIR={CKPT_DIR} から NHU_ が取得できません")
FAC_HIDDEN_UNIT = int(m.group(1))

# ------------------------- 自動生成パス ------------------------------
SINGLE_CKPT = CKPT_DIR_SINGLE / "pretrained_single_rbm.pth"
POTTS_CKPT = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"
SPLIT_JSON = DATA_DIR / "split_info.json"
RESULT_DIR = CKPT_DIR / f"eval_epoch_{EPOCH}_topN_{TOP_N}_samples_{NUM_SAMPLES}"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_TXT = RESULT_DIR / "evaluation_summary.txt"

# ----------------------------- 乱数シード -----------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ======================  共通ユーティリティ  =========================
_summary_buf: list[str] = []


def log(msg: str = "") -> None:
    """コンソールとテキストに二重出力"""
    _summary_buf.append(msg)
    print(msg)


def load_split_indices(dataset: RnaSeqBetaDataset, split_path: Path):
    with open(split_path, "r") as f:
        split = json.load(f)
    train_set, test_set = set(split["train_seqs"]), set(split["test_seqs"])

    train_idx, test_idx = [], []
    for i in range(len(dataset)):
        _, _, _, seq = dataset.get_full_record(i)
        (test_idx if seq in test_set else train_idx).append(i)
    return train_idx, test_idx, train_set, test_set


def get_top_n_test(dataset: RnaSeqBetaDataset, test_indices: Sequence[int], N: int):
    data_list = [
        (i, *dataset.get_full_record(i)[2:4]) for i in test_indices
    ]  # (idx, rc, seq)
    data_list.sort(key=lambda x: x[1], reverse=True)
    return [(idx, seq, rc) for idx, rc, seq in data_list[:N]]


def tensor_from_indices(dataset: RnaSeqBetaDataset, indices, device):
    v_batch, bidx_batch = [], []
    for i in indices:
        v, bidx, _, _ = dataset.get_full_record(i)
        v_batch.append(v.unsqueeze(0))
        bidx_batch.append(bidx)
    return torch.cat(v_batch).to(device), torch.tensor(
        bidx_batch, device=device, dtype=torch.long
    )


def sequences_from_samples(v_tensor: torch.Tensor) -> List[str]:
    return [onehot_to_rna_seq(v_tensor[i].cpu()) for i in range(v_tensor.size(0))]


def overlap_ratio(listA: Sequence[str], listB: Sequence[str]) -> float:
    return len(set(listA) & set(listB)) / float(len(listA)) if listA else 0.0


# -------------------------- 可視化系 -------------------------------


def scatter_freq_vs_metrics(
    freqs,
    recon_s,
    pl_s,
    recon_p,
    pl_p,
    out_png: Path,
    top_n_label="TopN",
):
    x_vals = np.log10(np.array(freqs) + 1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].scatter(x_vals, recon_s, label="SingleRBM", alpha=0.7, marker="o")
    ax[0].scatter(x_vals, recon_p, label="PottsRBM", alpha=0.7, marker="s")
    ax[0].set_xlabel("log10(read_counts + 1)")
    ax[0].set_ylabel("Reconstruction Error")
    ax[0].set_title(f"{top_n_label}: Reconstruction Error")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].scatter(x_vals, pl_s, label="SingleRBM", alpha=0.7, marker="o")
    ax[1].scatter(x_vals, pl_p, label="PottsRBM", alpha=0.7, marker="s")
    ax[1].set_xlabel("log10(read_counts + 1)")
    ax[1].set_ylabel("neg_logPL")
    ax[1].set_title(f"{top_n_label}: neg_logPL")
    ax[1].legend()
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    log(f"[INFO] Saved scatter => {out_png}")


def compute_and_print_corr(x: np.ndarray, y, label: str):
    pear_r, pear_p = pearsonr(x, y)
    spear_r, spear_p = spearmanr(x, y)
    log(
        f"[CORR] {label:32s} | Pearson r={pear_r:+.4f} (p={pear_p:.2e}), "
        f"Spearman ρ={spear_r:+.4f} (p={spear_p:.2e})"
    )


def hist_qq_plot(diff: np.ndarray, title: str, out_png: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].hist(diff, bins=50, alpha=0.7, edgecolor="k")
    ax[0].set_title(f"{title} diff: Histogram")
    ax[0].set_xlabel("Difference")
    ax[0].set_ylabel("Count")

    (osm, osr), (slope, intercept, _) = probplot(diff, dist="norm")
    ax[1].scatter(osm, osr, s=20)
    ax[1].plot(osm, slope * osm + intercept, lw=2)
    ax[1].set_title(f"{title} diff: QQ-plot")
    ax[1].set_xlabel("Theoretical Quantiles")
    ax[1].set_ylabel("Ordered Values")

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    log(f"[INFO] Saved diff plot => {out_png}")


# ---------------------- 統計ユーティリティ -------------------------


def cohens_dz(diff: np.ndarray) -> float:
    return diff.mean() / diff.std(ddof=1)


def rank_biserial_corr(diff: np.ndarray) -> float:
    n = diff.size
    if n == 0:
        return np.nan
    ranks = np.argsort(np.argsort(np.abs(diff))) + 1
    pos = diff > 0
    neg = diff < 0
    r_pos = ranks[pos].sum()
    r_neg = ranks[neg].sum()
    return (r_pos - r_neg) / (n * (n + 1) / 2)


# ============================ main ================================


def main() -> None:
    dataset = RnaSeqBetaDataset(DATA_DIR)
    train_idx, test_idx, train_seqs, test_seqs = load_split_indices(dataset, SPLIT_JSON)

    device = pick_free_gpu()
    log(f"[INFO] device={device}")

    D, Q = dataset.get_mode_length(), 4
    num_betas = dataset.get_num_betas()
    H = D * FAC_HIDDEN_UNIT

    single_rbm = SingleBetaRBM(D, Q, H).to(device)
    single_rbm.load_state_dict(
        torch.load(SINGLE_CKPT, map_location=device)["model_state_dict"]
    )
    single_rbm.eval()

    potts_rbm = BetaPottsRBM(D, Q, H, num_betas).to(device)
    potts_rbm.load_state_dict(
        torch.load(POTTS_CKPT, map_location=device)["model_state_dict"]
    )
    potts_rbm.eval()

    log(f"[INFO] Loaded singleRBM => {SINGLE_CKPT}")
    log(f"[INFO] Loaded pottsRBM  => {POTTS_CKPT}\n")

    # ------------------ Top-N テスト ------------------
    topN_data = get_top_n_test(dataset, test_idx, TOP_N)
    idx_list = [tpl[0] for tpl in topN_data]
    v_topN, bidx_topN = tensor_from_indices(dataset, idx_list, device)

    re_s = reconstruction_error_single(single_rbm, v_topN)
    pl_s = compute_pseudo_likelihood_incr_single(
        single_rbm, v_topN, single_random_site=False
    )
    re_p = reconstruction_error(potts_rbm, v_topN, bidx_topN)
    pl_p = compute_pseudo_likelihood_incr(
        potts_rbm, v_topN, bidx_topN, single_random_site=False
    )

    log(f"=== Test Top-{TOP_N} average metrics ===")
    log(f"  SingleRBM: recon={re_s:.4f}, neg_logPL={pl_s:.4f}")
    log(f"  PottsRBM : recon={re_p:.4f}, neg_logPL={pl_p:.4f}\n")

    # bar chart
    plt.figure(figsize=(6, 4))
    plt.bar([0.85, 1.15], [re_s, re_p], width=0.25, label="Recon Error")
    plt.bar([1.15 + 0.25, 1.15 + 0.55], [pl_s, pl_p], width=0.25, label="neg_logPL")
    plt.xticks([1, 1.4], ["SingleRBM", "PottsRBM"])
    plt.title(f"Top-{TOP_N} : avg metrics")
    plt.legend()
    plt.tight_layout()
    bar_png = RESULT_DIR / "topN_metrics_bar.png"
    plt.savefig(bar_png, dpi=150)
    plt.close()
    log(f"[INFO] Saved bar => {bar_png}")

    # ---- 個々の配列 ----
    freq_list, recon_s_list, pl_s_list, recon_p_list, pl_p_list = (
        [],
        [],
        [],
        [],
        [],
    )
    for idx, seq, rc in topN_data:
        oh, b_, _, _ = dataset.get_full_record(idx)
        oh = oh.unsqueeze(0).to(device)
        b_t = torch.tensor([b_], device=device, dtype=torch.long)

        recon_s_list.append(reconstruction_error_single(single_rbm, oh))
        pl_s_list.append(
            compute_pseudo_likelihood_incr_single(
                single_rbm, oh, single_random_site=False
            )
        )

        recon_p_list.append(reconstruction_error(potts_rbm, oh, b_t))
        pl_p_list.append(
            compute_pseudo_likelihood_incr(potts_rbm, oh, b_t, single_random_site=False)
        )
        freq_list.append(rc)

    log_freq = np.log10(np.array(freq_list) + 1)
    compute_and_print_corr(log_freq, recon_s_list, "SingleRBM  Recon vs. freq")
    compute_and_print_corr(log_freq, recon_p_list, "PottsRBM   Recon vs. freq")
    compute_and_print_corr(log_freq, pl_s_list, "SingleRBM  neg_logPL vs. freq")
    compute_and_print_corr(log_freq, pl_p_list, "PottsRBM   neg_logPL vs. freq")
    log()

    scatter_freq_vs_metrics(
        freq_list,
        recon_s_list,
        pl_s_list,
        recon_p_list,
        pl_p_list,
        RESULT_DIR / "scatter_freq_vs_metrics.png",
        f"Top-{TOP_N}",
    )

    # ---- 統計的比較 ----
    log(f"=== Paired statistical comparison (Top-{TOP_N}) ===")
    diff_recon = np.array(recon_p_list) - np.array(recon_s_list)
    diff_pl = np.array(pl_p_list) - np.array(pl_s_list)

    hist_qq_plot(
        diff_recon, "Reconstruction Error", RESULT_DIR / "recon_diff_hist_qq.png"
    )
    hist_qq_plot(diff_pl, "neg_logPL", RESULT_DIR / "pl_diff_hist_qq.png")

    sw_recon_stat, sw_recon_p = shapiro(diff_recon)
    sw_pl_stat, sw_pl_p = shapiro(diff_pl)
    log(f"[Shapiro] Reconstruction diff W={sw_recon_stat:.4f}, p={sw_recon_p:.3e}")
    log(f"[Shapiro] neg_logPL diff      W={sw_pl_stat:.4f}, p={sw_pl_p:.3e}")

    t_recon, p_recon = ttest_rel(recon_p_list, recon_s_list)
    d_recon = cohens_dz(diff_recon)
    t_pl, p_pl = ttest_rel(pl_p_list, pl_s_list)
    d_pl = cohens_dz(diff_pl)
    log(
        f"[t-test]  Reconstruction t={t_recon:+.4f}, p={p_recon:.3e}, d_z={d_recon:+.3f}"
    )
    log(f"[t-test]  neg_logPL      t={t_pl:+.4f}, p={p_pl:.3e}, d_z={d_pl:+.3f}")

    w_recon, wp_recon = wilcoxon(diff_recon)
    r_recon = rank_biserial_corr(diff_recon)
    w_pl, wp_pl = wilcoxon(diff_pl)
    r_pl = rank_biserial_corr(diff_pl)
    log(
        f"[Wilcoxon] Reconstruction W={w_recon:.1f}, p={wp_recon:.3e}, r={r_recon:+.3f}"
    )
    log(f"[Wilcoxon] neg_logPL      W={w_pl:.1f}, p={wp_pl:.3e}, r={r_pl:+.3f}")

    better_cnt = (diff_pl < 0).sum()
    log(f"[COUNT] Potts better on neg_logPL: {better_cnt} / {TOP_N}\n")

    # ---- テキストに保存 ----
    SUMMARY_TXT.write_text("\n".join(_summary_buf), encoding="utf-8")
    log(f"[INFO] Summary written to => {SUMMARY_TXT}\n")

    # ------------------ 大量サンプリング ------------------
    log("[INFO] Sampling from 2 models …")
    v_samp_single = sample_from_single_rbm(single_rbm, NUM_SAMPLES, BURN_IN, device)
    seq_single = [
        s for s in sequences_from_samples(v_samp_single) if s not in train_seqs
    ]

    seq_potts: List[str] = []
    per_beta = NUM_SAMPLES // num_betas + 1
    for bidx in range(num_betas):
        v_samp_p = sample_from_rbm(potts_rbm, bidx, per_beta, BURN_IN, device)
        seq_potts.extend(sequences_from_samples(v_samp_p))
    seq_potts = [s for s in seq_potts[:NUM_SAMPLES] if s not in train_seqs]

    uniq_single = len(set(seq_single))
    uniq_potts = len(set(seq_potts))
    log("=== Unique sequences among samples (train 除外) ===")
    log(
        f"  SingleRBM: {uniq_single:6d} / {len(seq_single):6d}  "
        f"(uniqueness = {uniq_single/len(seq_single):.3f})"
    )
    log(
        f"  PottsRBM : {uniq_potts:6d} / {len(seq_potts):6d}  "
        f"(uniqueness = {uniq_potts/len(seq_potts):.3f})\n"
    )

    freq_single = Counter(seq_single)
    freq_potts = Counter(seq_potts)
    freq_test = Counter()
    for i in test_idx:
        _, _, rc, seq = dataset.get_full_record(i)
        freq_test[seq] += rc

    test_rank = [s for s, _ in freq_test.most_common(MAX_N)]
    ov_s, ov_p = [], []
    for n in range(1, MAX_N + 1):
        top_s = [s for s, _ in freq_single.most_common(n)]
        top_p = [s for s, _ in freq_potts.most_common(n)]
        ref = test_rank[:n]
        ov_s.append(overlap_ratio(ref, top_s))
        ov_p.append(overlap_ratio(ref, top_p))

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, MAX_N + 1), ov_s, label="SingleRBM")
    plt.plot(range(1, MAX_N + 1), ov_p, label="PottsRBM")
    plt.xlabel("N")
    plt.ylabel("Overlap@N / N")
    plt.title(f"Overlap vs. test-topN (N ≤ {MAX_N})")
    plt.grid(True)
    plt.legend()
    overlap_png = RESULT_DIR / "overlap_at_N.png"
    plt.tight_layout()
    plt.savefig(overlap_png, dpi=150)
    plt.close()
    log(f"[INFO] Saved overlap => {overlap_png}\n")

    log("--- Overlap@N table (first 20) ---")
    for n, so, po in zip(range(1, 21), ov_s[:20], ov_p[:20]):
        log(f"  N={n:3d}: SingleRBM={so:.3f}, PottsRBM={po:.3f}")


# -------------------------- 実行 -----------------------------------
if __name__ == "__main__":
    try:
        main()
    except ImportError:
        print(
            "[ERROR] 依存パッケージ (scipy / torch / matplotlib 等) を確認してください。",
            file=sys.stderr,
        )
        raise
