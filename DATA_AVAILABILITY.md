# Data Availability Notes

The repository contains both small test data and research datasets.

## Bundled Test Data

`data/toy_data_10` is the default smoke-test dataset. It is small enough for
CPU-only checks and should remain in the source release.

## Research Data

The larger `data/` datasets and `selex_data/` processed count tables are used
for manuscript reproduction and model validation. The public source release
keeps processed count tables and placeholder raw-data directories, but does not
redistribute non-toy raw FASTQ, spreadsheet, or archive inputs unless their
terms have been documented separately.

Before mirroring raw FASTQ, spreadsheet, or archive files to a public host,
confirm that redistribution is allowed by the original data source or by the
data owner. If redistribution is not cleared, publish accession identifiers,
DOIs, repository links, or request instructions instead of copying the raw
files into this repository.

The default public release should be data-light and include:

- code and configuration,
- `data/toy_data_10`,
- processed count tables required for figure reproduction,
- `paper_results` and the companion `model-data` bundle,
- a citation or accession table for raw reads when those identifiers are
  available.

The source exporter supports this mode and excludes non-toy raw files:

```bash
bash scripts/release/export_public_source.sh --data-light \
  --output ../raptqa-source-public-data-light.tar.gz
```

## Model Artifacts

`paper_results` is the compact manuscript artifact bundle. It includes
integrity hashes in `paper_results/SHA256SUMS.txt`.

The full model-data bundle is managed separately at the workspace level as
`model-data/` and should be published as a release asset or data archive, not
as generated files under `source/artifacts/`.

Model checkpoints and generated candidate tables are released only to the
extent that the project contributors hold the necessary rights in the trained
parameters, generated outputs, and processed tables. They do not grant rights
in any upstream raw reads beyond the processed form included here.
