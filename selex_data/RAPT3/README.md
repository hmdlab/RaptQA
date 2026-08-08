# RAPT3 / Integrin αVβ3 dataset

RAPT3 is the repository identifier for the Integrin αVβ3 HT-SELEX
dataset spanning rounds R3-R6. The source reads are available from the DDBJ
Sequence Read Archive as
[DRA009384](https://ddbj.nig.ac.jp/resource/sra-submission/DRA009384).

## Released files

```text
selex_data/RAPT3/
|-- metadata/
|   |-- release_provenance.json
|   `-- split_info.json
|-- processed/
|   |-- counts/
|   |   |-- RAPT3-3R_Result_Counts.csv
|   |   |-- RAPT3-4R_Result_Counts.csv
|   |   |-- RAPT3-5R_Result_Counts.csv
|   |   `-- RAPT3-6R_Result_Counts.csv
|   `-- csv/
|       `-- round_stats.csv
`-- SHA256SUMS.txt
```

Each count table contains `Aptamer_sequence` and `read_counts`.
`read_counts` is the raw integer number of reads represented by each sequence
row.

The released CSVs include extracted reads of 37-43 nt. For modeling, the loader
converts DNA `T` to RNA `U` and selects the read-count-weighted modal length,
40 nt. The resulting model input contains 125,156 sequence–round records,
117,423 unique sequences, and 228,594 reads.
`processed/csv/round_stats.csv` gives the corresponding summary for each
round.

## Fixed split

`metadata/split_info.json` defines the sequence-level split:

- configured split seed: `1234`
- training sequences: `105,681`
- test sequences: `11,742`
- split-file SHA-256:
  `850865aff805ea8e925bc1109877231e9a322e32d3002108562f3bff90850785`
- ordered training-sequence SHA-256:
  `93367779451d7b9a8dc30850b0cced6844def8880e69c8825a4bf2acc135c8c9`
- ordered test-sequence SHA-256:
  `f8663062f54ad7c02618a97ab863c4158a6df5ca9c1eee27d398e9191a9c3f7b`

The split covers the full 40-nt sequence union without overlap. The archived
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

Public runs DRR201870-DRR201873 map in order to R3-R6. With SRA Toolkit
installed, replay the extraction from the repository root:

```bash
bash scripts/download_raw_data.sh RAPT3
```

The helper uses the operational 36-nt forward extraction anchor
`AATACGACTCACTATAGGGAGAACTTCGACCAGAAG` and reverse marker
`TATGTGCGCATACATGGATCCTC`, and requests a 40-nt random region. Replay output is
written below `selex_data/RAPT3/raw/` for comparison and does not overwrite the
versioned count tables.
