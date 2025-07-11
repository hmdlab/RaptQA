#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fastq2csv_random_region.py
--------------------------
FASTQ → CSV（可変領域のみ）変換スクリプト

- GGGAAGCTCCGTCGAGCT  … PREFIX  (18 nt)
- TACGCCTGCGTAGCTCCT … SUFFIX  (18 nt)

上記で挟まれた配列（random_region）だけを
Aptamer_sequence 列に出力し、同一配列を集計する。
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# ─── 固定配列 ──────────────────────────────────────────────
PREFIX = "GGGAAGCTCCGTCGAGCT"
SUFFIX = "TACGCCTGCGTAGCTCCT"


def extract_random(seq: str) -> str | None:
    """PREFIX と SUFFIX に挟まれた可変領域を返す（見つからなければ None）"""
    try:
        start = seq.index(PREFIX) + len(PREFIX)
        end = seq.index(SUFFIX, start)
        return seq[start:end]
    except ValueError:  # どちらかが見つからない
        return None


def parse_fastq(path: Path) -> Counter[str]:
    """FASTQ を読み込み、random_region 出現回数を数える"""
    counter: Counter[str] = Counter()
    with path.open() as fh:
        while True:
            header = fh.readline()
            if not header:  # EOF
                break
            seq = fh.readline().strip()
            fh.readline()  # '+'
            fh.readline()  # quality

            rand = extract_random(seq)
            if rand:
                counter[rand] += 1
            else:
                print(
                    f"[WARN] 固定部が見つからない read をスキップ ({path.name})",
                    file=sys.stderr,
                )
    return counter


def fastq_to_csv(fq_path: Path) -> None:
    """FASTQ → CSV 1 本処理"""
    seq_counts = parse_fastq(fq_path)
    total_reads = sum(seq_counts.values())
    if total_reads == 0:
        print(
            f"[WARN] {fq_path} に有効な read がありません。スキップします。",
            file=sys.stderr,
        )
        return

    prefix_name = fq_path.stem  # basename
    sorted_items = sorted(seq_counts.items(), key=lambda x: x[1], reverse=True)

    rows = []
    for rank, (rand_seq, count) in enumerate(sorted_items, start=1):
        seqid = f"{prefix_name}-{rank:03d}-{count}"
        freq = count / total_reads
        rows.append(
            {
                "SeqID": seqid,
                "Aptamer_sequence": rand_seq,
                "read_counts": count,
                "Freq": freq,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = fq_path.with_suffix(".csv")
    df.to_csv(csv_path, index=True)  # “Unnamed: 0” がインデックス
    print(f"[OK] {fq_path.name} → {csv_path.name}  ({len(df)} unique random regions)")


def main() -> None:
    target_dir = Path(".")
    fastq_files = list(target_dir.glob("*.fastq"))
    if not fastq_files:
        print("*.fastq が見つかりません。", file=sys.stderr)
        return
    for fq in fastq_files:
        fastq_to_csv(fq)


if __name__ == "__main__":
    main()
