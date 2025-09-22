#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fastq_htselex_dataset_extractor.py
==================================
HT-SELEX の各ラウンド FASTQ から、データセット項目（Filtering→raw/filtered/unique・
Frequency・Enrichment）を抽出し、CSVおよびLaTeX表、論文体裁の図版（PNG/PDF）を出力する。

実装上の安全対策：
  - LaTeXの \caption に含まれる特殊文字（%, _, &, #, $, { }, ~, ^, \）を自動エスケープ
  - \label はデータセット固有タグ（DATA_DIR由来）をサフィックス付与して一意化
  - 長見出しは \makecell で二段化し、必要に応じ \resizebox{\textwidth}{!}{...} で幅内に収める
  - 配列セルは \texttt{\seqsplit{...}} で等幅＆改行可能化、Topテーブルは \small

変更点（本版）：
  - フィルタリング理由表（filter_failures.tex）は \resizebox を使わない（列が少ないため）
  - テーブルのcaptionから他論文（RaptRanker等）依存の記述を除去し、自己完結化
  - 配列Top表は Top 50 固定（TOP_N = 50）
  - MIN_LEN == MAX_LEN の場合は長さを「random region length (fixed)」1行で出力
  - 【本修正】round_stats.tex の % 列（filtered_over_raw / unique_over_raw / unique_over_filtered）を厳密に小数点 2 桁に固定（to_latex の formatters で制御）。CSV は従来どおり。
  - 【本修正】round_stats.tex から len(mean) と total reads for frequency を除外（CSV には残す）。
  - 【本修正】GC（gc_mean）と PHRED（mean_phred_raw / mean_phred_filtered）も LaTeX 出力で小数点以下 2 桁に統一。
"""

from __future__ import annotations

import gzip
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ────────────────────────────────────────────────────────────────────
# 入力（ここで設定する。引数にしない）
# ────────────────────────────────────────────────────────────────────
FORWARD_PRIMER = "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG"
REVERSE_PRIMER = "TATGTGCGCATACATGGATCCTC"
DATA_DIR = Path("./RAPT3/fastq")
MIN_LEN = 40
MAX_LEN = 40

# FORWARD_PRIMER = "GGGAAGCTCCGTCGAGCT"
# REVERSE_PRIMER = "TACGCCTGCGTAGCTCCT"
# DATA_DIR = Path("./RAPT4/fastq")
# MIN_LEN = 35
# MAX_LEN = 35

# FORWARD_PRIMER = "TAATACGACTCACTATAGGGAGAGAACATCGC"
# REVERSE_PRIMER = "GCAACGCTCTGACTC"
# DATA_DIR = Path("./TBc10")
# MIN_LEN = 35
# MAX_LEN = 35

# FORWARD_PRIMER = "TCACTATAGGGA"
# REVERSE_PRIMER = "CTCGAG"
# DATA_DIR = Path("./CDga7")
# MIN_LEN = 25
# MAX_LEN = 25

# 出力のTop N（表／棒グラフ）
TOP_N = 50  # ★ Top 50 固定

# 図の体裁
DPI = 300
SAVE_PDF = True  # PNGに加えてPDFも保存（論文用ベクタ版）

# ラウンド番号の抽出パターン（{num}R を検出）
ROUND_REGEX = re.compile(r"(\d+)R")


# ────────────────────────────────────────────────────────────────────
# ユーティリティ
# ────────────────────────────────────────────────────────────────────
def open_maybe_gzip(path: Path):
    """拡張子で自動判別して開く"""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def extract_random_region(
    seq: str, fwd: str, rev: str
) -> Optional[Tuple[str, Tuple[int, int]]]:
    """
    PREFIX(fwd) と SUFFIX(rev) に挟まれた random region を返す。
    返り値: (random_seq, (start, end))  start/endはrandomのインデックス範囲 [start, end)
    見つからなければ None
    """
    try:
        s = seq.find(fwd)
        if s < 0:
            return None
        start = s + len(fwd)
        e = seq.find(rev, start)
        if e < 0:
            return None
        return seq[start:e], (start, e)
    except Exception:
        return None


def gc_content(seq: str) -> float:
    s = seq.upper()
    a = s.count("A")
    u = s.count("U") + s.count("T")
    g = s.count("G")
    c = s.count("C")
    denom = a + u + g + c
    return (g + c) / denom if denom else float("nan")


def detect_round_from_name(path: Path) -> Optional[int]:
    """
    ファイル名から {num}R を検出して int を返す。
    見つからなければ None
    """
    m = ROUND_REGEX.search(path.name)
    return int(m.group(1)) if m else None


# ────────────────────────────────────────────────────────────────────
# FASTQ パース＆集計
# ────────────────────────────────────────────────────────────────────
def parse_fastq_and_count(
    path: Path, fwd: str, rev: str, min_len: int, max_len: int
) -> dict:
    """
    1本のFASTQから、raw/filtered/unique、fail理由別件数、seqカウント等を集計。
    戻り値 dict には以下が入る：
      raw_reads, filtered_reads, counts (Counter), fail_reasons (dict),
      mean_phred_raw, mean_phred_filtered, gc_mean, len_mean
    """
    counts: Counter[str] = Counter()
    fail = {"no_prefix": 0, "no_suffix": 0, "length_out_of_range": 0}

    raw_reads = 0
    filtered_reads = 0

    # 品質（PHRED）: raw は全塩基、filtered は random region 部分
    phred_sum_raw = 0.0
    bases_raw = 0
    phred_sum_filtered = 0.0
    bases_filtered = 0

    # 長さ・GC 統計はユニーク配列ベースで行う
    gc_vals: List[float] = []
    len_vals: List[int] = []

    with open_maybe_gzip(path) as fh:
        while True:
            header = fh.readline()
            if not header:
                break  # EOF
            seq = fh.readline().strip()
            fh.readline()  # '+'
            qual = fh.readline().strip()
            raw_reads += 1

            # raw PHRED（全塩基）
            bases_raw += len(qual)
            if qual:
                phred_sum_raw += sum((ord(c) - 33) for c in qual)

            rr = extract_random_region(seq, fwd, rev)
            if rr is None:
                # prefix または suffix が無い
                if seq.find(fwd) < 0:
                    fail["no_prefix"] += 1
                else:
                    fail["no_suffix"] += 1
                continue

            rand_seq, (rs, re) = rr  # rs/re: random regionの開始/終端インデックス
            L = len(rand_seq)
            if L < min_len or L > max_len:
                fail["length_out_of_range"] += 1
                continue

            filtered_reads += 1
            counts[rand_seq] += 1

            # filtered PHRED（random部分のみ）
            if qual and re <= len(qual):
                subq = qual[rs:re]
                bases_filtered += len(subq)
                phred_sum_filtered += sum((ord(c) - 33) for c in subq)

    # ユニーク配列ベースの長さ・GC
    if counts:
        uniq = list(counts.keys())
        len_vals = [len(s) for s in uniq]
        gc_vals = [gc_content(s) for s in uniq]

    mean_phred_raw = (phred_sum_raw / bases_raw) if bases_raw > 0 else float("nan")
    mean_phred_filtered = (
        (phred_sum_filtered / bases_filtered) if bases_filtered > 0 else float("nan")
    )

    out = {
        "raw_reads": raw_reads,
        "filtered_reads": filtered_reads,
        "counts": counts,
        "fail_reasons": fail,
        "mean_phred_raw": mean_phred_raw,
        "mean_phred_filtered": mean_phred_filtered,
        "gc_mean": float(np.nanmean(gc_vals)) if gc_vals else float("nan"),
        "len_mean": float(np.mean(len_vals)) if len_vals else float("nan"),
    }
    return out


# ────────────────────────────────────────────────────────────────────
# Frequency / Enrichment
# ────────────────────────────────────────────────────────────────────
def compute_frequency_enrichment(round_counts: Dict[int, Counter[str]]) -> pd.DataFrame:
    """
    round_counts[r]: Counter(seq -> count)
    戻り値：列 [sequence, round, count, frequency, enrichment, prev_observed, seq_len, gc_content]
    enrichment は前ラウンドfreqが0/未観測なら NA
    """
    rounds = sorted(round_counts.keys())
    rows = []
    totals = {r: sum(round_counts[r].values()) for r in rounds}

    # ラウンド毎の frequency
    freq_map: Dict[int, Dict[str, float]] = {}
    for r in rounds:
        tot = totals[r] if totals[r] > 0 else 1.0
        freq_map[r] = {s: c / tot for s, c in round_counts[r].items()}

    for i, r in enumerate(rounds):
        prev = rounds[i - 1] if i > 0 else None
        for s, c in round_counts[r].items():
            fr = freq_map[r][s]
            prev_obs = False
            enr = np.nan
            if prev is not None and s in round_counts[prev] and totals[prev] > 0:
                prev_obs = True
                fp = freq_map[prev][s]
                enr = (fr / fp) if fp > 0 else np.nan
            rows.append(
                {
                    "sequence": s,
                    "round": r,
                    "count": int(c),
                    "frequency": fr,
                    "enrichment": enr,
                    "prev_observed": int(prev_obs),
                    "seq_len": len(s),
                    "gc_content": gc_content(s),
                }
            )
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────
# 可視化（1図1軸・論文体裁）
# ────────────────────────────────────────────────────────────────────
def _setup_matplotlib():
    mpl.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.titlelocation": "left",
            "axes.grid": False,
        }
    )


def save_both(fig: plt.Figure, out_png: Path):
    fig.tight_layout()
    fig.savefig(out_png)
    if SAVE_PDF:
        fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def plot_line(rounds: List[int], ys: List[float], ylabel: str, title: str, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(rounds, ys, marker="o")
    ax.set_xlabel("Round")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(rounds)
    save_both(fig, out)


def plot_hist_reads(reads: List[int], round_label: str, out_dir: Path):
    if not reads:
        return
    arr = np.asarray(reads, dtype=float)
    arr = arr[arr > 0]
    if arr.size == 0:
        return
    min_exp = int(np.floor(np.log10(arr.min())))
    max_exp = int(np.ceil(np.log10(arr.max())))
    bins = np.logspace(min_exp, max_exp, num=(max_exp - min_exp) * 5 + 1, base=10.0)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(arr, bins=bins)
    ax.set_xscale("log")
    ax.set_xlabel("read_counts (log scale)")
    ax.set_ylabel("frequency")
    ax.set_title(f"Read-count distribution – {round_label}")
    tick_vals = [10**n for n in range(min_exp, max_exp + 1)]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels([f"{int(v)}" for v in tick_vals])
    save_both(fig, out_dir / f"hist_reads_{round_label}.png")


def plot_bar_top(round_label: str, items: List[Tuple[str, int]], out_dir: Path):
    if not items:
        return
    seqs, counts = zip(*items)
    n = len(seqs)
    max_len = max(len(s) for s in seqs)
    fig_width = min(8.0, max(4.0, n * 0.12))
    fig, ax = plt.subplots(figsize=(fig_width, 3.2))
    ax.bar(range(n), counts, width=0.7)
    ax.set_xticks(range(n))
    fontsize = 4 if max_len > 40 else 5 if max_len > 30 else 6
    ax.set_xticklabels(seqs, rotation=90, fontsize=fontsize)
    ax.set_ylabel("Read counts")
    ax.set_title(f"Top {n} sequences – {round_label}")
    save_both(fig, out_dir / f"bar_top{n}_{round_label}.png")


# ────────────────────────────────────────────────────────────────────
# LaTeX 出力（安全化＋体裁統一）
# ────────────────────────────────────────────────────────────────────
def _escape_caption(s: Optional[str]) -> Optional[str]:
    """\\caption に渡す文字列の危険文字をエスケープ"""
    if s is None:
        return None
    repl = {
        "\\": r"\textbackslash{}",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "_": r"\_",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\~{}",
        "^": r"\^{}",
    }
    out = s
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def _dataset_tag() -> str:
    """
    ラベル一意化のためのタグを DATA_DIR から導出。
    例）./RAPT3/fastq → "RAPT3" ／ ./CDga7 → "CDga7"
    """
    try:
        base = DATA_DIR.resolve()
        tag = base.parent.name if base.name.lower() in {"fastq", "fq"} else base.name
        tag = re.sub(r"[^A-Za-z0-9_-]+", "", tag)  # ラベルに安全な文字だけ残す
        return tag or "DATA"
    except Exception:
        return "DATA"


def _mono_seq(s: str) -> str:
    """配列セルを \texttt + \seqsplit で等幅・可読に"""
    return rf"\texttt{{\seqsplit{{{s}}}}}"


ROUND_COL_MAP = {
    "round": "round",
    "raw": "raw",
    "filtered": "filtered",
    "unique": "unique",
    "filtered_over_raw": r"\makecell{filtered\\over raw (\%)}",
    "unique_over_raw": r"\makecell{unique\\over raw (\%)}",
    "unique_over_filtered": r"\makecell{unique\\over filtered (\%)}",
    "total_reads_for_frequency": r"\makecell{total reads\\for frequency}",
    "len_mean": r"\makecell{len\\(mean)}",
    "gc_mean": r"\makecell{GC\\(mean)}",
    "mean_phred_raw": r"\makecell{PHRED\\(raw)}",
    "mean_phred_filtered": r"\makecell{PHRED\\(filtered)}",
}

FAIL_COL_MAP = {
    "round": "round",
    "no_prefix": r"\makecell{no\\prefix}",
    "no_suffix": r"\makecell{no\\suffix}",
    "length_out_of_range": r"\makecell{length\\out of range}",
}


def write_latex_table(
    df: pd.DataFrame,
    out_path: Path,
    caption: Optional[str] = None,
    label: Optional[str] = None,
    *,
    fontsize: Optional[str] = None,  # 例: '\\small'
    center: bool = True,
    auto_resize: bool = False,  # True で \resizebox{\textwidth}{!}{...}
    formatters: Optional[Dict[str, Callable[[object], str]]] = None,
):
    """
    LaTeX table 環境を自前で構築して出力。
    - 見出しに \makecell などの生LaTeXを使うため escape=False
    - セル中に危険文字が入らない前提（本スクリプトの列は数値/短語/配列）
    - captionは別途安全化
    """
    safe_caption = _escape_caption(caption)
    safe_label = f"{label}_{_dataset_tag()}" if label else None

    # tabular 本体のみ生成（caption/labelは自前で付ける）
    tabular = df.to_latex(
        index=False,
        escape=False,
        na_rep="NA",
        longtable=False,
        formatters=formatters,
    )
    lines: List[str] = []
    lines.append(r"\begin{table}[htbp]")
    if center:
        lines.append(r"\centering")
    if fontsize:
        lines.append(fontsize)
    if safe_caption:
        lines.append(rf"\caption{{{safe_caption}}}")
    if safe_label:
        lines.append(rf"\label{{{safe_label}}}")
    if auto_resize:
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(tabular)
        lines.append(r"}")
    else:
        lines.append(tabular)
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines))


def write_filtering_parameters_tex(out_dir: Path):
    """
    Filteringパラメータ表を出力。
    - MIN_LEN == MAX_LEN のとき：長さは 1 行（'random region length (fixed)'）
    - それ以外：'minimum length' と 'maximum length' の 2 行
    - プライマー配列は \texttt{\seqsplit{...}} で等幅表示
    """
    rows = [
        {"parameter": "forward primer", "value": _mono_seq(FORWARD_PRIMER)},
        {"parameter": "reverse primer", "value": _mono_seq(REVERSE_PRIMER)},
    ]
    if MIN_LEN == MAX_LEN:
        rows.append(
            {"parameter": "random region length (fixed)", "value": f"{MIN_LEN} nt"}
        )
    else:
        rows.extend(
            [
                {"parameter": "minimum length", "value": f"{MIN_LEN} nt"},
                {"parameter": "maximum length", "value": f"{MAX_LEN} nt"},
            ]
        )
    df = pd.DataFrame(rows)
    write_latex_table(
        df,
        out_dir / "filtering_parameters.tex",
        caption="Filtering parameters used in this analysis (primer exact match and random region length).",
        label="tab:filtering_parameters",
        fontsize=None,
        center=True,
        auto_resize=False,
    )


# ────────────────────────────────────────────────────────────────────
# メイン
# ────────────────────────────────────────────────────────────────────
def main() -> None:
    if not DATA_DIR.exists():
        print(f"[ERROR] {DATA_DIR} not found.", file=sys.stderr)
        sys.exit(1)

    _setup_matplotlib()
    out_dir = DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    fastq_files = sorted([p for p in DATA_DIR.glob("*.fastq*") if p.is_file()])
    if not fastq_files:
        print(f"[ERROR] No FASTQ found in {DATA_DIR}", file=sys.stderr)
        sys.exit(1)

    # ファイル→ラウンド番号
    round_files: Dict[int, List[Path]] = defaultdict(list)
    for fq in fastq_files:
        r = detect_round_from_name(fq)
        if r is None:
            print(
                f"[WARN] Could not detect round from filename: {fq.name}. Skipped.",
                file=sys.stderr,
            )
            continue
        #   {num}R マッチしたファイルだけ残す
        round_files[r].append(fq)

    if not round_files:
        print("[ERROR] No files with {num}R pattern. Abort.", file=sys.stderr)
        sys.exit(1)

    # ラウンドごとの集計
    round_counts: Dict[int, Counter[str]] = {}
    round_raw: Dict[int, int] = {}
    round_filtered: Dict[int, int] = {}
    round_unique: Dict[int, int] = {}
    round_fail_totals: Dict[int, Dict[str, int]] = {}
    round_gc_mean: Dict[int, float] = {}
    round_len_mean: Dict[int, float] = {}
    round_q_raw: Dict[int, float] = {}
    round_q_filtered: Dict[int, float] = {}

    for r in sorted(round_files.keys()):
        cnt = Counter()
        raw = 0
        filt = 0
        fail_tot = {"no_prefix": 0, "no_suffix": 0, "length_out_of_range": 0}
        gc_vals: List[float] = []
        len_vals: List[float] = []
        q_raw_vals: List[float] = []
        q_filt_vals: List[float] = []

        for fq in round_files[r]:
            res = parse_fastq_and_count(
                fq, FORWARD_PRIMER, REVERSE_PRIMER, MIN_LEN, MAX_LEN
            )
            raw += res["raw_reads"]
            filt += res["filtered_reads"]
            cnt.update(res["counts"])
            fail = res["fail_reasons"]
            for k in fail_tot:
                fail_tot[k] += fail.get(k, 0)

            if not math.isnan(res["gc_mean"]):
                gc_vals.append(res["gc_mean"])
            if not math.isnan(res["len_mean"]):
                len_vals.append(res["len_mean"])
            if not math.isnan(res["mean_phred_raw"]):
                q_raw_vals.append(res["mean_phred_raw"])
            if not math.isnan(res["mean_phred_filtered"]):
                q_filt_vals.append(res["mean_phred_filtered"])

        round_counts[r] = cnt
        round_raw[r] = raw
        round_filtered[r] = filt
        round_unique[r] = len(cnt)
        round_fail_totals[r] = fail_tot
        round_gc_mean[r] = float(np.mean(gc_vals)) if gc_vals else float("nan")
        round_len_mean[r] = float(np.mean(len_vals)) if len_vals else float("nan")
        round_q_raw[r] = float(np.mean(q_raw_vals)) if q_raw_vals else float("nan")
        round_q_filtered[r] = (
            float(np.mean(q_filt_vals)) if q_filt_vals else float("nan")
        )

    # ── ラウンドサマリ表 ─────────────────────────────────────
    rows = []
    rounds_sorted = sorted(round_counts.keys())
    for r in rounds_sorted:
        raw = round_raw[r]
        fil = round_filtered[r]
        uq = round_unique[r]
        rows.append(
            {
                "round": f"{r}R",
                "raw": raw,
                "filtered": fil,
                "unique": uq,
                "filtered_over_raw": (fil / raw) if raw else np.nan,
                "unique_over_raw": (uq / raw) if raw else np.nan,
                "unique_over_filtered": (uq / fil) if fil else np.nan,
                "total_reads_for_frequency": fil,  # Σcount と同義
                "len_mean": round_len_mean[r],
                "gc_mean": round_gc_mean[r],
                "mean_phred_raw": round_q_raw[r],
                "mean_phred_filtered": round_q_filtered[r],
            }
        )
    df_round = pd.DataFrame(rows)
    df_round.to_csv(out_dir / "round_stats.csv", index=False)

    # LaTeX 表示用：%列は数値のままにし、列削除→rename→formatters で厳密に 2 桁表示
    df_round_disp = (
        df_round.assign(
            filtered_over_raw=lambda d: (d["filtered_over_raw"] * 100),
            unique_over_raw=lambda d: (d["unique_over_raw"] * 100),
            unique_over_filtered=lambda d: (d["unique_over_filtered"] * 100),
        )
        # 要望：len(mean) と total reads for frequency を LaTeX から削除（CSVは維持）
        .drop(
            columns=["len_mean", "total_reads_for_frequency"], errors="ignore"
        ).rename(columns=ROUND_COL_MAP)
    )

    # 2 桁固定のフォーマッタ
    def _fmt_pct(x: object) -> str:
        try:
            if x is None:
                return "NA"
            xf = float(x)
            return "NA" if math.isnan(xf) else f"{xf:.2f}"
        except Exception:
            return "NA"

    def _fmt_2dec(x: object) -> str:
        try:
            if x is None:
                return "NA"
            xf = float(x)
            return "NA" if math.isnan(xf) else f"{xf:.2f}"
        except Exception:
            return "NA"

    # % 列 ＋ GC / PHRED 列を 2 桁で出力
    pct_cols_disp = [
        ROUND_COL_MAP["filtered_over_raw"],
        ROUND_COL_MAP["unique_over_raw"],
        ROUND_COL_MAP["unique_over_filtered"],
    ]
    float_cols_disp = [
        ROUND_COL_MAP["gc_mean"],
        ROUND_COL_MAP["mean_phred_raw"],
        ROUND_COL_MAP["mean_phred_filtered"],
    ]
    latex_formatters: Dict[str, Callable[[object], str]] = {
        **{col: _fmt_pct for col in pct_cols_disp},
        **{col: _fmt_2dec for col in float_cols_disp},
    }

    # ★ 自己完結な説明に修正
    write_latex_table(
        df_round_disp,
        out_dir / "round_stats.tex",
        caption=(
            "Round-wise summary of raw reads, filtered reads, unique sequences, "
            "and derived ratios. Percent columns indicate percentages (%)."
        ),
        label="tab:round_summary",
        fontsize=None,
        center=True,
        auto_resize=True,  # 長表は確実に紙幅内へ
        formatters=latex_formatters,
    )

    # ── Filtering失敗理由ログ（CSV / LaTeX） ───────────────────
    fail_rows = []
    for r in rounds_sorted:
        fr = round_fail_totals[r]
        fail_rows.append({"round": f"{r}R", **fr})
    df_fail = pd.DataFrame(fail_rows)
    df_fail.to_csv(out_dir / "filter_failures.csv", index=False)

    df_fail_disp = df_fail.rename(columns=FAIL_COL_MAP)

    # ★ リサイズ無し（列が少ないため）
    write_latex_table(
        df_fail_disp,
        out_dir / "filter_failures.tex",
        caption="Counts of reads removed by each filtering reason (primer mismatch or random-region length out of range).",
        label="tab:filter_failures",
        fontsize=None,
        center=True,
        auto_resize=False,  # ← 変更点
    )

    # ── per-seq Frequency / Enrichment ───────────────────────
    df_seq = compute_frequency_enrichment(round_counts)
    df_seq.to_csv(out_dir / "sequence_round_metrics.csv", index=False)

    # 各ラウンドTop 50表（LaTeX）と図
    for r in rounds_sorted:
        cnt = round_counts[r]
        if not cnt:
            continue
        top_items = sorted(cnt.items(), key=lambda x: x[1], reverse=True)[:TOP_N]
        sub = df_seq[df_seq["round"] == r].set_index("sequence")
        data = []
        for s, c in top_items:
            fr = float(sub.loc[s, "frequency"]) if s in sub.index else np.nan
            en = float(sub.loc[s, "enrichment"]) if s in sub.index else np.nan
            data.append({"sequence": s, "count": c, "frequency": fr, "enrichment": en})
        df_top = pd.DataFrame(data)

        # 配列セルを等幅フォントにして改行可能化
        if "sequence" in df_top.columns:
            df_top["sequence"] = df_top["sequence"].map(_mono_seq)

        df_top = df_top.rename(
            columns={
                "sequence": "sequence",
                "count": "count",
                "frequency": "frequency",
                "enrichment": "enrichment",
            }
        )

        write_latex_table(
            df_top,
            out_dir / f"top_sequences_R{r}.tex",
            caption=f"Top {len(df_top)} sequences in round {r} by read counts, with per-round frequency and enrichment.",
            label=f"tab:topseq_R{r}",
            fontsize="\\small",  # Topテーブルは小さめで
            center=True,
            auto_resize=False,  # 配列は \seqsplit 済み。可読性優先でリサイズなし
        )

        # 図：read_counts のヒスト／Topバー
        plot_hist_reads([c for _, c in cnt.items()], f"R{r}", out_dir)
        plot_bar_top(f"R{r}", [(d["sequence"], int(d["count"])) for d in data], out_dir)

    # ── 図（推移） ───────────────────────────────────────────
    plot_line(
        rounds_sorted,
        [round_filtered[r] for r in rounds_sorted],
        ylabel="Total read counts (filtered)",
        title="Total reads per round",
        out=out_dir / "reads_vs_round.png",
    )

    dup_rate = []
    for r in rounds_sorted:
        fil = round_filtered[r]
        uq = round_unique[r]
        dup_rate.append(1.0 - (uq / fil) if fil else np.nan)
    plot_line(
        rounds_sorted,
        dup_rate,
        ylabel="Duplication rate (1 - unique/filtered)",
        title="Duplication rate per round",
        out=out_dir / "duplication_rate_vs_round.png",
    )

    uniq_frac = [
        (round_unique[r] / round_filtered[r]) if round_filtered[r] else np.nan
        for r in rounds_sorted
    ]
    plot_line(
        rounds_sorted,
        uniq_frac,
        ylabel="unique / filtered",
        title="Unique fraction per round",
        out=out_dir / "unique_ratio_vs_round.png",
    )

    plot_line(
        rounds_sorted,
        [round_gc_mean[r] for r in rounds_sorted],
        ylabel="GC fraction",
        title="Mean GC of unique sequences per round",
        out=out_dir / "gc_mean_vs_round.png",
    )

    plot_line(
        rounds_sorted,
        [round_len_mean[r] for r in rounds_sorted],
        ylabel="Length (nt)",
        title="Mean length of unique sequences per round",
        out=out_dir / "len_mean_vs_round.png",
    )

    # Filtering parameters（LaTeX）
    write_filtering_parameters_tex(out_dir)

    print("[INFO] Finished. All CSV/TeX/tables/figures were saved into the data dir.")


if __name__ == "__main__":
    main()
