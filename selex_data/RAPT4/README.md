# RAPT4 / hFGF9 dataset

RAPT4 is the repository identifier for the hFGF9 HT-SELEX dataset spanning
rounds R1-R6. The source reads are available from the DDBJ Sequence Read
Archive as
[DRA019577](https://ddbj.nig.ac.jp/resource/sra-submission/DRA019577).

## Released files

```text
selex_data/RAPT4/
|-- metadata/
|   |-- release_provenance.json
|   `-- split_info.json
|-- processed/
|   |-- counts/
|   |   |-- RAPT4-1R.csv
|   |   |-- ...
|   |   `-- RAPT4-6R.csv
|   `-- csv/
|       `-- round_stats.csv
`-- SHA256SUMS.txt
```

Each count table contains `Aptamer_sequence` and `read_counts`.
`read_counts` is the raw integer number of reads represented by each sequence
row.

The released CSVs include extracted reads of 1-60 nt. For modeling, the loader
converts DNA `T` to RNA `U` and selects the read-count-weighted modal length,
35 nt. The resulting model input contains 123,166 sequence–round records,
121,460 unique sequences, and 152,589 reads.
`processed/csv/round_stats.csv` gives the corresponding summary for each
round.

## Fixed split

`metadata/split_info.json` defines the sequence-level split:

- configured split seed: `1234`
- training sequences: `109,314`
- test sequences: `12,146`
- split-file SHA-256:
  `b6de6b10eff21f3d580031660f99c7540479ce1cb131beb3f577cfef05998efd`
- ordered training-sequence SHA-256:
  `9db9fc472c98a4f3d933fdbfa2b878ed988cf6e29e5d32f00a45a433b608c7ef`
- ordered test-sequence SHA-256:
  `1840d1c496d58fe033f76f9a94faa17d2d91d15c9d9fca64dcaa761f053da8bf`

The split covers the full 35-nt sequence union without overlap. The archived
resolved training configuration and the public reference configuration both
record split seed `1234`. The split file contains the complete membership but
no generation metadata, so the stored sequence lists and their ordered SHA-256
digests define the release split.

The processed dataset has no separate version identifier. `SHA256SUMS.txt`
identifies the exact released files, and `metadata/release_provenance.json`
records the DRA run mapping and the configurations used to verify the split
seed. Dataset caches named `.rna_seq_beta_cache_v*.pt` are derived locally,
ignored by Git, and excluded from the release.

## Raw-data replay

Public runs DRR615208-DRR615213 map in order to R1-R6. With SRA Toolkit
installed, replay the extraction from the repository root:

```bash
bash scripts/download_raw_data.sh RAPT4
```

The helper uses forward marker `GGGAAGCTCCGTCGAGCT` and reverse marker
`TACGCCTGCGTAGCTCCT`, and requests a 35-nt random region. Replay output is
written below `selex_data/RAPT4/raw/` for comparison and does not overwrite the
versioned count tables.
