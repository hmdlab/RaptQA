# RAPT1 / TG2 dataset

RAPT1 is the repository identifier for the human transglutaminase 2 (TG2)
HT-SELEX dataset spanning rounds R0-R8. The source reads are available from the
DDBJ Sequence Read Archive as
[DRA009383](https://ddbj.nig.ac.jp/resource/sra-submission/DRA009383).

## Released files

```text
selex_data/RAPT1/
|-- metadata/
|   `-- split_info.json
|-- processed/counts/
|   |-- RAPT1-0R.csv
|   |-- ...
|   `-- RAPT1-8R.csv
`-- SHA256SUMS.txt
```

Each count table contains `Aptamer_sequence` and `read_counts`.
`read_counts` preserves the multiplicity encoded in the processed sequence
headers and is not log-transformed.

The released CSVs retain extracted reads of 28-32 nt. Across all rounds, the
loader identifies 30 nt as the read-count-weighted modal length and uses that
length for training and evaluation. The resulting model input contains 317,548
round-specific records, 306,989 unique sequences, and 546,627 reads. Retaining
the original length range keeps the released files as the canonical byte-level
inputs while the loader applies the characterized 30-nt selection.

## Fixed split

`metadata/split_info.json` defines the sequence-level split:

- split seed: `1234`
- training sequences: `276,291`
- test sequences: `30,698`
- split-file SHA-256:
  `c1d9c439f3378b606d8ce5949d901e0f7b4f1c03d4bcc0913f31a995198f39c7`
- ordered training-sequence SHA-256:
  `84624a90e6dc38357421b61a4ec2ba969a496b2821a5e4ce9085113d6f2efdcc`
- ordered test-sequence SHA-256:
  `aa240eb6f778238a55bc85b5ad4fa610db7b19535d17e72025c24062fb1ba710`

The split covers the full 30-nt sequence union without overlap. The sequence
digests fix membership and order independently of the surrounding JSON
metadata. Dataset caches named `.rna_seq_beta_cache_v*.pt` are derived locally,
ignored by Git, and excluded from the release.

## Raw-data replay

Public runs DRR201861-DRR201869 map to R0-R8. With SRA Toolkit installed, replay
the extraction from the repository root:

```bash
bash scripts/download_raw_data.sh RAPT1
```

The helper uses DNA primer markers `GGGAGCAGGAGAGAGGTCAGATG` and
`CCTATGCGTGCTAGTGTGA`, treats a repeated forward primer as a concatemer
boundary, and retains regions of 28-32 nt. The released checksums identify the
model inputs independently of filesystem location or regenerated row order.
