#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_qubo.py ― RBM → QUBO → Amplify v1.x  (近傍 TOP-K 付き CSV)

依存 : torch, numpy, pandas, amplify>=1.0, fixstars-client, rapidfuzz
"""

from __future__ import annotations

import re
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from amplify import Poly, ToshibaSQBM2Client, VariableGenerator, one_hot, solve
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

# ──────────────────────────────────────────────────────────
# 設定
# ──────────────────────────────────────────────────────────
# DATA_DIR = Path("./toy_data_10")
# CKPT_PATH = Path(
#     "./toy_data_10/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_2000_epochsPre_2000_cd_10_usePCD_True_NHU_8/checkpoint_epoch_1999.pth"
# )


# DATA_DIR = Path("./rna_csv")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
# )
# WEIGHT_CONSTRAINT = 0.1  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./rna_csv")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )
# WEIGHT_CONSTRAINT = 0.5  # pretrained_single_rbm


# DATA_DIR = Path("./rna_csv_log")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
# )
# WEIGHT_CONSTRAINT = 0.1  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./rna_csv_log")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )
# WEIGHT_CONSTRAINT = 0.5  # pretrained_single_rbm


# DATA_DIR = Path("./RAPT20")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.1_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
# )
# WEIGHT_CONSTRAINT = 0.1  # checkpoint_epoch_XXXX.pth


# DATA_DIR = Path("./RAPT20")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     "./RAPT20/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
# )
# WEIGHT_CONSTRAINT = 0.5  # pretrained_single_rbm


# DATA_DIR = Path("./RAPT20_log")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
# )
# WEIGHT_CONSTRAINT = 0.1  # checkpoint_epoch_XXXX.pth


DATA_DIR = Path("./RAPT20_log")  # SELEX CSV 保存ディレクトリ
CKPT_PATH = Path(
    "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
)
WEIGHT_CONSTRAINT = 0.5  # pretrained_single_rbm


TOP_K_SOL = 100  # 取得解数
NEAR_K = 5  # 最近傍件数
TIMEOUT_MS = 10_000
# TIMEOUT_MS = 1_000
AMPLIFY_TOKEN = "SQBM+2/RmUdcBUi8aoT3JX2LYXwPWYwO3LRNKCZ"
CSV_ENCODING = "utf-8-sig"


# ───────────────────────── 出力ディレクトリ ─────────────────────────
def get_out_dir(ckpt: Path) -> Path:
    m = re.search(r"epoch[_\-]?(\d+)", ckpt.stem, re.IGNORECASE)
    out = ckpt.parent / f"epoch_{m.group(1)}" if m else ckpt.parent
    out.mkdir(exist_ok=True)
    return out


OUT_DIR = get_out_dir(CKPT_PATH)


# ─────────────────────── checkpoint → numpy ───────────────────────
def load_rbm_params(ckpt: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = torch.load(ckpt, map_location="cpu")
    st = st["model_state_dict"] if "model_state_dict" in st else st
    W = next(v for k, v in st.items() if k.endswith("W")).cpu().numpy()
    bV = next(v for k, v in st.items() if k.endswith("b_v")).cpu().numpy()
    bH = next(v for k, v in st.items() if k.endswith("b_h")).cpu().numpy()
    return W, bV, bH


# ───────────────────────── QUBO モデル ─────────────────────────
def build_model(
    W: np.ndarray, b_v: np.ndarray, b_h: np.ndarray, weight_constraint: float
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
        np.abs(W).max(), np.abs(b_v).max(), np.abs(b_h).max(), 1.0
    )
    return obj + lam * one_hot(v, axis=1), v, h


# ────────── Amplify 最適化 + 隠れ寄与・h_on 付与 ──────────
def solve_model(
    W: np.ndarray, b_h: np.ndarray, model: Poly, v, h, top_k: int
) -> List[dict]:
    cli = ToshibaSQBM2Client()
    cli.token = AMPLIFY_TOKEN
    cli.parameters.timeout = timedelta(milliseconds=TIMEOUT_MS)
    cli.parameters.maxout = 1_000_000

    res = solve(model, cli, filter_solution=True)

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
) -> Tuple[List[str], Dict[str, int], Dict[str, float]]:
    seq_cnt: Dict[str, float] = {}
    for csv_path in sorted(DATA_DIR.glob("*R*.csv")):
        df = pd.read_csv(csv_path)
        if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
            continue
        for _, row in df.iterrows():
            seq = str(row["Aptamer_sequence"]).upper().replace("T", "U").strip()
            if len(seq) == target_len:
                seq_cnt[seq] = seq_cnt.get(seq, 0.0) + float(row["read_counts"])
    if not seq_cnt:
        raise RuntimeError("No target-length sequences found.")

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
    queries = [s["sequence"] for s in solutions]
    distmat = cdist(queries, orig_list, scorer=Levenshtein.distance)
    for qi, sol in enumerate(solutions):
        order = sorted(
            range(len(orig_list)),
            key=lambda idx: (
                distmat[qi, idx],
                rank_map[orig_list[idx]],
                orig_list[idx],
            ),
        )
        sol["nearest"] = [
            {
                "seq": orig_list[idx],
                "dist": int(distmat[qi, idx]),
                "orig_count": cnt_map[orig_list[idx]],
                "orig_rank": rank_map[orig_list[idx]],
            }
            for idx in order[:NEAR_K]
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
        model, v_var, h_var = build_model(W, b_v, b_h, WEIGHT_CONSTRAINT)
        sols = solve_model(W, b_h, model, v_var, h_var, TOP_K_SOL)

        orig, rank_map, cnt_map = load_original_sequences(target_len=W.shape[0])
        add_nearest_info(sols, orig, rank_map, cnt_map)

        save_csv(sols)

        # 先頭 5 解プレビュー
        for s in sols[:5]:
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
