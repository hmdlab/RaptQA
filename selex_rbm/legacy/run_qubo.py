#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_qubo.py ― RBM → QUBO → Amplify v1.x  (近傍 TOP-K 付き CSV)
"""

from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

import re
import os
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from amplify import AmplifyClient, Poly, ToshibaSQBM2Client, VariableGenerator, one_hot, solve
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

warn_legacy_module(__name__)

# ──────────────────────────────────────────────────────────
# 設定
# ──────────────────────────────────────────────────────────


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.05_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 197000
# WEIGHT_CONSTRAINT = 0.1  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.2  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# # WEIGHT_CONSTRAINT = 0.2  # MAX_HIDDENS=0の場合
# WEIGHT_CONSTRAINT = 0.1  # MAX_HIDDENS=10の場合


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.05  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre10000_epE1000_epG_1000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.2  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE16_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
# MAX_HIDDENS: int = 0
# WEIGHT_CONSTRAINT = 0.23

# MAX_HIDDENS: int = 20
# WEIGHT_CONSTRAINT = 0.05


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
# MAX_HIDDENS: int = 0
# WEIGHT_CONSTRAINT = 4

# MAX_HIDDENS: int = 30
# WEIGHT_CONSTRAINT = 0.5


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
# MAX_HIDDENS: int = 0
# WEIGHT_CONSTRAINT = 1

# MAX_HIDDENS: int = 30
# WEIGHT_CONSTRAINT = 0.5


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre100000000000_epE10000_epG_10000_epMain0_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0/pretrainE_beta8_frozenG"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.05  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.01_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.02  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.2  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
# WEIGHT_CONSTRAINT = 0.2  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT4")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.0001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGFalse_Npre1000000_epE100000_epG_10000_epMain0_cdPre10_usePCDTrue_hE8_hG4_batch1024_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 199999
# WEIGHT_CONSTRAINT = 0.05  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT4")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.0001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGFalse_Npre1000000_epE100000_epG_10000_epMain0_cdPre10_usePCDTrue_hE8_hG4_batch1024_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE100000_epG_10000_epMain500000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 499999
# WEIGHT_CONSTRAINT = 0.05  # checkpoint_epoch_XXXX.pth


DATA_DIR = Path("./RAPT3")
CKPT_DIR = DATA_DIR / Path(
    "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
)
EPOCH: int = 199999
WEIGHT_CONSTRAINT = 2.5


CKPT_PATH = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"

# WEIGHT_CONSTRAINT = 0.5  # pretrained_single_rbm


TOP_K_SOL = 3000  # 取得解数
NEAR_K = 10  # 最近傍件数
TIMEOUT_MS = 10_000
# TIMEOUT_MS = 1_000
AMPLIFY_TOKEN = os.environ.get("AMPLIFY_TOKEN_SQBM") or os.environ.get("AMPLIFY_TOKEN")
CSV_ENCODING = "utf-8-sig"
MAX_HIDDENS = 0  # 同時にONになる隠れユニット数（h_on の最大値）
# MAX_HIDDENS = 20
# MAX_HIDDENS = 5
# NUM_SOLVES = 20
# NUM_SOLVES = 100
NUM_SOLVES = 10000


# ───────────────────────── 出力ディレクトリ ─────────────────────────
def build_out_dir(
    base: Path,
    *,
    epoch: int,
    top_k: int,
    timeout_ms: int,
    weight_constraint: float,
    max_hiddens: int,
    num_solves: int,
    add_timestamp: bool = False,
) -> Path:
    """
    計算条件を組み込んだ出力ディレクトリを生成する。
    """
    tag = f"ep{epoch}_k{top_k}_wc{weight_constraint}_mh{max_hiddens}_to{timeout_ms}_ns{num_solves}"
    if add_timestamp:
        tag += "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = base / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


OUT_DIR = build_out_dir(
    CKPT_DIR,
    epoch=EPOCH,
    top_k=TOP_K_SOL,
    timeout_ms=TIMEOUT_MS,
    weight_constraint=WEIGHT_CONSTRAINT,
    num_solves=NUM_SOLVES,
    max_hiddens=MAX_HIDDENS,
)


# ─────────────────────── checkpoint → numpy ───────────────────────
# def load_rbm_params(ckpt: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
#     st = torch.load(ckpt, map_location="cpu")
#     st = st["model_state_dict"] if "model_state_dict" in st else st
# W = next(v for k, v in st.items() if k.endswith("W")).cpu().numpy()
# bV = next(v for k, v in st.items() if k.endswith("b_v")).cpu().numpy()
# bH = next(v for k, v in st.items() if k.endswith("b_h")).cpu().numpy()
# return W, bV, bH


def load_rbm_params(
    ckpt: Path,
    *,
    use_beta_scaling: bool = False,
    beta_idx: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Checkpoint から **E 系パラメータ (W, b_v, b_h)** を読み込む。

    Parameters
    ----------
    ckpt : Path
        .pth ファイルへのパス（SingleRBM でも MultiTemperatureRBM でも可）
    use_beta_scaling : bool, optional
        True の場合は MultiTemperatureRBM で β を掛けて E 項をスケールする。
        近年の実装では **β 掛けは既に不要** なので既定は False。
    beta_idx : int, optional
        use_beta_scaling=True の場合に参照する β インデックス。

    Returns
    -------
    W_E : np.ndarray (D,Q,H_E)
    b_v : np.ndarray (D,Q)
    b_h : np.ndarray (H_E,)
    """
    st_raw = torch.load(ckpt, map_location="cpu")
    st = st_raw["model_state_dict"] if "model_state_dict" in st_raw else st_raw

    # ---------------- E 系パラメータを抽出 ----------------
    W_E = next(v for k, v in st.items() if k.endswith("W")).cpu()
    b_vE = next(v for k, v in st.items() if k.endswith("b_v")).cpu()
    b_hE = next(v for k, v in st.items() if k.endswith("b_h")).cpu()

    # ---------------- 必要なら β でスケール ----------------
    if use_beta_scaling and "beta_schedule.head" in st:
        #   fixed_betas / head+diff_params の両ケースに対応
        if "beta_schedule.fixed_betas" in st:
            all_betas = st["beta_schedule.fixed_betas"].cpu()
        else:
            head = st["beta_schedule.head"].cpu()
            diffs = F.softplus(st["beta_schedule.diff_params"]).cpu()
            tail = 1.0 + torch.cumsum(diffs, dim=0)
            all_betas = torch.cat([head, tail], dim=0)

        beta_val = all_betas[beta_idx].item()
        W_E = beta_val * W_E
        b_vE = beta_val * b_vE
        b_hE = beta_val * b_hE

    # G 系 (U, c_v, b_ht) は無視
    return W_E.numpy(), b_vE.numpy(), b_hE.numpy()


# ───────────────────────── QUBO モデル ─────────────────────────
def build_model(
    W: np.ndarray,
    b_v: np.ndarray,
    b_h: np.ndarray,
    weight_constraint: float,
    max_hiddens: int = 0,
) -> Tuple[Poly, np.ndarray, np.ndarray]:
    D, Q = b_v.shape
    H = b_h.shape[0]
    gen = VariableGenerator()
    v = gen.array("Binary", shape=(D, Q))
    h = gen.array("Binary", shape=(H,))

    obj = (-b_v * v).sum() + (-b_h * h).sum()
    for i in range(D):
        for k in range(Q):
            for j in range(H):
                obj += -W[i, k, j] * v[i, k] * h[j]

    lam = weight_constraint * max(
        # np.abs(W).max(), np.abs(b_v).max(), np.abs(b_h).max(), 1.0
        np.abs(W).max(),
        np.abs(b_v).max(),
        np.abs(b_h).max(),
    )

    from amplify import less_equal

    if max_hiddens > 0:
        # 隠れユニットの ON 件数を制限する制約
        obj += less_equal(h.sum(), max_hiddens) * lam

    return obj + lam * one_hot(v, axis=1), v, h


# ────────── Amplify 最適化 + 隠れ寄与・h_on 付与 ──────────
def solve_model(
    cli: AmplifyClient,
    W: np.ndarray,
    b_h: np.ndarray,
    model: Poly,
    v,
    h,
    top_k: int = 10,
    num_solves: int = 1,
) -> List[dict]:

    res = solve(model, cli, filter_solution=True, num_solves=num_solves)

    base = np.array(["A", "C", "G", "U"])
    seq_seen: set[str] = set()
    sols: List[dict] = []

    D, Q, H = W.shape
    W_flat = W.reshape(D * Q, H)

    for sol in res.solutions:
        v_mat = v.decode(sol.values)  # (D,Q)
        h_vec = h.decode(sol.values).astype(int)
        seq = "".join(base[v_mat.argmax(axis=1)])
        if seq in seq_seen:
            continue

        weight_term = -(W_flat.T @ v_mat.flatten())
        bias_term = -b_h
        contrib = ((weight_term + bias_term) * h_vec).tolist()

        sols.append(
            {
                "rank": len(sols) + 1,
                "objective": sol.objective,
                "sequence": seq,
                "h_bits": h_vec.tolist(),
                "h_on": int(h_vec.sum()),
                "contri": contrib,
            }
        )
        seq_seen.add(seq)
        if len(sols) >= top_k:
            break
    return sols


# ────────── 元配列集合読み込み（mode length） ──────────
def load_original_sequences(
    target_len: int,
    beta_idx: int = -1,
) -> Tuple[List[str], Dict[str, int], Dict[str, float]]:
    """
    指定された β インデックス（round）に対応する CSV だけを読み込む。

    Parameters
    ----------
    target_len : int
        取り込み対象とするシーケンス長（mode length）
    beta_idx : int, default -1
        0-based の β インデックス。負値なら Python の負インデックス同様に
        後ろから数えてサイクリックに解決される。
        例)  -1 → 最終ラウンド,  -2 → 最終-1 …。
    """
    patt = re.compile(r"(\d+)R", re.IGNORECASE)

    # --- (1) ディレクトリ内の R ファイルをラウンド番号付きで取得 ----------------
    round_file_pairs: List[Tuple[int, Path]] = []
    for f in sorted(DATA_DIR.glob("*R*.csv")):
        m = patt.search(f.name)
        if m:
            round_file_pairs.append((int(m.group(1)), f))

    if not round_file_pairs:
        raise RuntimeError(f"No *R*.csv found in {DATA_DIR}")

    # ラウンド番号で昇順ソート
    round_file_pairs.sort(key=lambda kv: kv[0])
    round_numbers = [r for r, _ in round_file_pairs]

    # --- (2) β インデックスをサイクリックに解決 -------------------------------
    sel_idx = beta_idx % len(round_file_pairs)
    target_round = round_numbers[sel_idx]

    # 同じラウンド番号の CSV が複数ある場合に備えてフィルタ
    target_csv_files = [f for r, f in round_file_pairs if r == target_round]

    # --- (3) 読み込み & target_len フィルタリング ------------------------------
    seq_cnt: Dict[str, float] = {}
    for csv_path in target_csv_files:
        df = pd.read_csv(csv_path)
        if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
            continue
        for seq_raw, rc in zip(df["Aptamer_sequence"], df["read_counts"]):
            seq = str(seq_raw).upper().replace("T", "U").strip()
            if len(seq) == target_len:
                seq_cnt[seq] = seq_cnt.get(seq, 0.0) + float(rc)

    if not seq_cnt:
        raise RuntimeError(f"No sequences of length {target_len} found in round {target_round}.")

    ranked = sorted(seq_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    rank_map = {s: i + 1 for i, (s, _) in enumerate(ranked)}
    return [s for s, _ in ranked], rank_map, seq_cnt


# ────────── 近傍情報付与 ──────────
def add_nearest_info(
    solutions: List[dict],
    orig_list: List[str],
    rank_map: Dict[str, int],
    cnt_map: Dict[str, float],
) -> None:
    # 1) クエリと候補の距離行列を一括計算
    queries = [s["sequence"] for s in solutions]
    distmat = cdist(queries, orig_list, scorer=Levenshtein.distance)

    # 2) 辞書アクセスを回避するため配列に前変換
    rank_arr = np.fromiter((rank_map[s] for s in orig_list), dtype=np.int32)
    orig_arr = np.asarray(orig_list, dtype=object)  # object で可変長文字列

    k_buf = max(NEAR_K * 5, 32)  # argpartition で拾う候補数（余裕を持たせる）

    for qi, sol in enumerate(solutions):
        dist_row = distmat[qi]  # shape = (N_orig,)

        # --- Step-A : argpartition で「距離が小さい上位 k_buf 件」のインデックスを取得（O(N）） ---
        #   k_buf が N_orig を超えないように調整
        k_extract = min(k_buf, dist_row.size)
        idx_small = np.argpartition(dist_row, k_extract - 1)[:k_extract]

        # --- Step-B : 3 キー（dist, rank, seq）で安定ソート（サイズ k_buf ≪ N_orig） ---
        sub_dist = dist_row[idx_small]
        sub_rank = rank_arr[idx_small]
        sub_seq = orig_arr[idx_small]
        # np.lexsort は最後のキーが最優先 → (seq, rank, dist) の順に渡す
        lex_order = np.lexsort((sub_seq, sub_rank, sub_dist))
        order = idx_small[lex_order][:NEAR_K]

        sol["nearest"] = [
            {
                "seq": orig_list[idx],
                "dist": int(dist_row[idx]),
                "orig_count": cnt_map[orig_list[idx]],
                "orig_rank": rank_map[orig_list[idx]],
            }
            for idx in order
        ]


# ────────── CSV 保存（転置 & h_on 列追加）───────────
def save_csv(solutions: List[dict]) -> None:
    if not solutions:
        print("[WARN] no solutions")
        return

    H = len(solutions[0]["h_bits"])
    cols_base = (
        ["rank", "objective", "sequence"]
        + [f"h{i}" for i in range(H)]
        + ["h_on"]  # ← 追加
        + [f"c{i}" for i in range(H)]
    )
    for k in range(1, NEAR_K + 1):
        cols_base += [f"nearest{k}_seq", f"dist{k}", f"orig_count{k}", f"orig_rank{k}"]

    rows = []
    for sol in solutions:
        row = {
            "rank": sol["rank"],
            "objective": sol["objective"],
            "sequence": sol["sequence"],
        }
        row.update({f"h{i}": sol["h_bits"][i] for i in range(H)})
        row["h_on"] = sol["h_on"]
        row.update({f"c{i}": sol["contri"][i] for i in range(H)})
        for k, item in enumerate(sol["nearest"], start=1):
            row.update(
                {
                    f"nearest{k}_seq": item["seq"],
                    f"dist{k}": item["dist"],
                    f"orig_count{k}": item["orig_count"],
                    f"orig_rank{k}": item["orig_rank"],
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)[cols_base]  # 列順を固定
    df = df.set_index("rank").T  # ← 行列を転置
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"qubo_solutions_{ts}.csv"
    df.to_csv(out_path, encoding=CSV_ENCODING)
    print(f"[INFO] CSV saved → {out_path.resolve()}")


# ────────── main ──────────
def main() -> None:
    try:
        W, b_v, b_h = load_rbm_params(CKPT_PATH)
        model, v_var, h_var = build_model(W, b_v, b_h, WEIGHT_CONSTRAINT, MAX_HIDDENS)

        cli = ToshibaSQBM2Client()
        if not AMPLIFY_TOKEN:
            raise RuntimeError("Set AMPLIFY_TOKEN_SQBM or AMPLIFY_TOKEN before using SQBM.")
        cli.token = AMPLIFY_TOKEN
        cli.parameters.timeout = timedelta(milliseconds=TIMEOUT_MS)
        cli.parameters.maxout = 1_000_000
        cli.parameters.maxwait = timedelta(seconds=100_000)

        print(f"[INFO] AmplifyClient initialized with timeout={TIMEOUT_MS} ms")
        sols = solve_model(cli, W, b_h, model, v_var, h_var, TOP_K_SOL, NUM_SOLVES)
        print(f"[INFO] {len(sols)} solutions found.")

        orig, rank_map, cnt_map = load_original_sequences(target_len=W.shape[0])
        add_nearest_info(sols, orig, rank_map, cnt_map)

        save_csv(sols)

        # 先頭 20 解プレビュー
        for s in sols[:20]:
            h_on = s["h_on"]
            best = s["nearest"][0]
            print(
                f"[{s['rank']:3}] obj={s['objective']:.2f} "
                f"on={h_on}/{len(s['h_bits'])} "
                f"seq={s['sequence']} "
                f"→ {best['seq']} (d={best['dist']}, r={best['orig_rank']})"
            )
        print("Done.")

    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
