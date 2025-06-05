#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sample_rbm.py  –  cyclic β-index & mode-length filtering

* .pth の RBM (Single / BetaPotts) をロード
* BETA_IDX (負値可) で対象ラウンド CSV を 1 枚選択（巡回）
* Gibbs サンプリングで N_SAMPLES 個の RNA 配列を生成
* 生成配列 TOP_X を rapidfuzz Levenshtein で元 CSV 配列と比較
  (ただし元 CSV 配列は **mode length** のみ採用)
* 出力を stdout と JSON に保存し "Done." で終了
"""

from __future__ import annotations

import csv
import json
import re
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from selex_rbm_core import (
    BetaPottsRBM,
    SingleBetaRBM,
    onehot_to_rna_seq,
    pick_free_gpu,
    sample_from_rbm,
    sample_from_single_rbm,
)

# ----------------------------------------------------------------------
# ★ ハードコード設定 ★
# ----------------------------------------------------------------------

# DATA_DIR = Path("./toy_data_10")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./toy_data_10/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_2000_epochsPre_2000_cd_10_usePCD_True_NHU_8/checkpoint_epoch_1999.pth"
#     # "./toy_data_10/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_2000_epochsPre_2000_cd_10_usePCD_True_NHU_8/pretrained_single_rbm.pth"
# )


# DATA_DIR = Path("./rna_csv")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
#     "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )


# DATA_DIR = Path("./rna_csv_log")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
#     "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )


# DATA_DIR = Path("./RAPT20")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     "./RAPT20/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.1_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
# )

DATA_DIR = Path("./RAPT20_log")  # SELEX CSV 保存ディレクトリ
CKPT_PATH = Path(
    "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
    # "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
)


BETA_IDX: int = -1  # 巡回 β-idx (例: -1=最後, -2=最後から2番目…)
N_SAMPLES = 1_000_000  # Gibbs サンプル数
# N_SAMPLES = 1000  # Gibbs サンプル数
TOP_X = 100  # 頻度上位取得数
TOP_Y = 10  # 最近傍表示数
BURN_IN = 50
CSV_ENCODING = "utf-8-sig"  # Excel 互換 BOM 付き UTF-8


# ──────────────────────────── 0. 出力ディレクトリ ────────────────────────────
def get_out_dir(ckpt: Path) -> Path:
    """
    ckpt ファイル名に epoch 番号があれば <ckpt_dir>/epoch_#### を作成。
    """
    m = re.search(r"epoch[_\-]?(\d+)", ckpt.stem, re.IGNORECASE)
    out = ckpt.parent / f"epoch_{m.group(1)}" if m else ckpt.parent
    out.mkdir(exist_ok=True)
    return out


OUT_DIR = get_out_dir(CKPT_PATH)


# ──────────────────────────── 1. checkpoint → model ────────────────────────────
def load_rbm(ckpt_path: Path, device: torch.device) -> Tuple[str, torch.nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    W = next(v for k, v in state.items() if k.endswith("W"))
    D, Q, H = W.shape
    assert Q == 4, "Q=4 (A,C,G,U) のみ対応"

    if any(k.startswith("beta_schedule") for k in state):
        mdl_type = "BetaPottsRBM"
        K = (
            state["beta_schedule.diff_params"].shape[0] + 1
            if "beta_schedule.diff_params" in state
            else 1
        )
        model = BetaPottsRBM(D, Q, H, K).to(device)
    else:
        mdl_type = "SingleBetaRBM"
        model = SingleBetaRBM(D, Q, H).to(device)

    model.load_state_dict(state, strict=False)
    model.eval()
    return mdl_type, model, D


# ──────────────────────────── 2. ラウンド CSV 選択 ────────────────────────────
def list_round_files(data_dir: Path) -> List[Tuple[int, Path]]:
    patt = re.compile(r"(\d+)R", re.IGNORECASE)
    files = [
        (int(m.group(1)), f)
        for f in sorted(data_dir.glob("*.csv"))
        if (m := patt.search(f.name))
    ]
    if not files:
        raise FileNotFoundError(f"No *R*.csv in {data_dir}")
    return sorted(files)


def pick_round_file(data_dir: Path, cyclic_idx: int) -> Tuple[int, Path, int]:
    files = list_round_files(data_dir)
    idx = cyclic_idx % len(files)
    return *files[idx], idx


# ──────────────────────────── 3. CSV → mode-length dict ────────────────────────────
def load_mode_length_sequences(
    csv_path: Path, target_len: int | None = None
) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    if not {"Aptamer_sequence", "read_counts"}.issubset(df.columns):
        raise ValueError(f"{csv_path.name}: columns missing")
    len_sum: Dict[int, float] = defaultdict(float)
    rows: list[tuple[str, float]] = []
    for seq, rc in zip(df["Aptamer_sequence"], df["read_counts"]):
        seq_u = str(seq).upper().replace("T", "U").strip()
        rc_f = float(rc)
        rows.append((seq_u, rc_f))
        len_sum[len(seq_u)] += rc_f
    mode_len = max(len_sum.items(), key=lambda kv: kv[1])[0]
    sel_len = target_len if target_len is not None else mode_len
    return {s: rc for s, rc in rows if len(s) == sel_len}


# ──────────────────────────── 4. Gibbs サンプリング ────────────────────────────
def gibbs_generate(
    mdl_type: str,
    model: torch.nn.Module,
    beta_idx: int,
    n_samples: int,
    burn_in: int,
    device: torch.device,
) -> List[str]:
    if mdl_type == "SingleBetaRBM":
        vis = sample_from_single_rbm(model, n_samples, burn_in, device)
    else:
        vis = sample_from_rbm(model, beta_idx, n_samples, burn_in, device)
    return [onehot_to_rna_seq(vis[i]) for i in range(n_samples)]


# ──────────────────────────── 5. 最近傍検索 ────────────────────────────
def build_rank_map(seq_cnt: Dict[str, float]) -> Dict[str, int]:
    return {
        seq: r + 1
        for r, (seq, _) in enumerate(
            sorted(seq_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        )
    }


def nearest_map(
    queries: List[str],
    choices: List[str],
    choice_cnt: Dict[str, float],
    rank_map: Dict[str, int],
    top_y: int,
) -> Dict[str, List[Dict]]:
    dist = cdist(queries, choices, scorer=Levenshtein.distance)
    res: Dict[str, List[Dict]] = {}
    for qi, q in enumerate(queries):
        order = sorted(
            range(len(choices)),
            key=lambda ci: (dist[qi, ci], -choice_cnt[choices[ci]], choices[ci]),
        )
        res[q] = [
            {
                "sequence": choices[ci],
                "distance": int(dist[qi, ci]),
                "orig_count": choice_cnt[choices[ci]],
                "orig_rank": rank_map[choices[ci]],
            }
            for ci in order[:top_y]
        ]
    return res


# ──────────────────────────── 6. CSV 保存 ────────────────────────────
def write_csv(
    path: Path,
    samples: List[Tuple[str, int]],
    nearest: Dict[str, List[Dict]],
    top_y: int,
) -> None:
    header = ["sequence", "count"] + sum(
        (
            [f"nearest{y}_seq", f"dist{y}", f"orig_count{y}", f"orig_rank{y}"]
            for y in range(1, top_y + 1)
        ),
        [],
    )
    with path.open("w", newline="", encoding=CSV_ENCODING) as fp:
        w = csv.writer(fp)
        w.writerow(header)
        for seq, cnt in samples:
            row = [seq, cnt]
            for info in nearest[seq]:
                row += [
                    info["sequence"],
                    info["distance"],
                    info["orig_count"],
                    info["orig_rank"],
                ]
            row += [""] * (len(header) - len(row))
            w.writerow(row)


# ──────────────────────────── main ────────────────────────────
def main() -> None:
    try:
        device = pick_free_gpu()
        mdl_type, rbm, D = load_rbm(CKPT_PATH, device)

        round_num, csv_round, beta_idx = pick_round_file(DATA_DIR, BETA_IDX)

        orig_cnt = load_mode_length_sequences(csv_round, D)
        rank_map = build_rank_map(orig_cnt)
        orig_list = list(orig_cnt.keys())

        gen_seqs = gibbs_generate(mdl_type, rbm, beta_idx, N_SAMPLES, BURN_IN, device)
        top_samples = Counter(gen_seqs).most_common(TOP_X)

        nearest = nearest_map(
            [s for s, _ in top_samples], orig_list, orig_cnt, rank_map, TOP_Y
        )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_out = OUT_DIR / f"rbm_samples_{ts}.csv"
        write_csv(csv_out, top_samples, nearest, TOP_Y)

        meta = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "ckpt": str(CKPT_PATH),
            "ckpt_type": mdl_type,
            "round_num": round_num,
            "beta_idx": beta_idx,
            "samples": N_SAMPLES,
            "csv": csv_out.name,
        }
        (OUT_DIR / f"rbm_samples_{ts}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False)
        )

        print(f"[INFO] CSV saved → {csv_out.resolve()}")
        print("Done.")

    except Exception:  # pragma: no cover
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
