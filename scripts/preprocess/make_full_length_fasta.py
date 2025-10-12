#!/usr/bin/env python3
"""Generate a FASTA with fixed non-random regions added to toy_data_10.

This utility reads the dataset via RnaSeqBetaDataset, reconstructs full-length
sequences as prefix + random_region + suffix (T->U), and writes a FASTA file.

Usage:
  python -m scripts.preprocess.make_full_length_fasta \
      --data-dir ./data/toy_data_10/processed/counts \
      --output ./artifacts/struct_cache/toy_struct_full/toy_full.fa \
      --prefix GGGAA \
      --suffix UUCC
"""

from __future__ import annotations

import argparse
from pathlib import Path

from selex_rbm.data import RnaSeqBetaDataset


def _norm(seq: str) -> str:
    return seq.strip().upper().replace("T", "U")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    ds = RnaSeqBetaDataset(args.data_dir)
    prefix = _norm(args.prefix or "")
    suffix = _norm(args.suffix or "")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for seq_id in range(ds.num_seqs):
            rand = _norm(ds.id_to_sequence(seq_id))
            full = f"{prefix}{rand}{suffix}"
            fh.write(f">seq_{seq_id}\n{full}\n")
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

