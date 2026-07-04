# Public Release Procedure

Use this checklist before publishing the source on the web.

## Required Checks

```bash
ruff check .
python -m black --check --fast .
PYTHONPATH=. pytest -q
bash scripts/release/audit_public_source.sh
bash scripts/release/audit_git_history.sh
```

The working-tree audit rejects common credential patterns, local absolute
paths, internal machine/organization identifiers, generated caches, generated
artifact directories, non-toy raw read/archive files, and checksum drift in
`paper_results`. The history audit checks existing git refs for credential
patterns that were removed from the current files but would still be published
with the repository history.

## Git History

Do not publish private development history unless it has been scrubbed. If a
credential or private path ever appeared in history, use one of these release
methods:

1. Create a fresh public repository from a clean source export.
2. Rewrite history with a dedicated tool such as `git filter-repo`, then verify
   with the audit and a history search before pushing.

After any credential exposure, revoke and rotate the credential even if the
current working tree has been cleaned.

If `scripts/release/audit_git_history.sh` fails, a history-free export from
`scripts/release/export_public_source.sh` is still acceptable because the
export excludes VCS metadata.

## Source Archive

Create a source archive from the current filesystem snapshot:

```bash
bash scripts/release/export_public_source.sh ../raptqa-source-public.tar.gz
```

The exporter runs the public-source audit first and excludes VCS metadata,
virtual environments, caches, generated run directories, and generated artifact
logs.

If raw read redistribution is not yet cleared, create a data-light archive:

```bash
bash scripts/release/export_public_source.sh --data-light \
  --output ../raptqa-source-public-data-light.tar.gz
```

The data-light archive keeps code, toy data, processed count tables,
`paper_results`, and `selex_data`, but excludes large raw read folders and
spreadsheet/archive inputs for the non-toy datasets.

## License Review

Before publication, confirm that:

- `LICENSE` and `NOTICE` describe the repository-level license.
- `THIRD_PARTY_LICENSES.md` lists direct runtime and development
  dependencies.
- optional external tools and solver services are documented as separate
  installations with their own terms.
- non-toy raw data are absent from the source tree unless redistribution terms
  have been documented in `DATA_AVAILABILITY.md`.

## Data

For a data-light source release, exclude raw FASTQ/spreadsheet/archive files
whose redistribution terms are not documented, then provide accession or data
availability links instead. Keep `data/toy_data_10`, processed count tables
needed by the manuscript, `paper_results`, and the companion `model-data`
release asset when reproduction is the goal.
