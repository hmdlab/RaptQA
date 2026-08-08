# Third-party licenses and terms

RaptQA's [MPL-2.0 software license](LICENSE) and
[CC BY 4.0 artifact license](DATA_LICENSE.md) apply only to rights held by the
RaptQA contributors. Third-party datasets, packages, SDKs, solver services, and
documentation retain their own licenses and terms.

## Python packages

The direct dependencies below are not relicensed by RaptQA. When redistributing
an environment or binary bundle, include the notices required by each package
and review the transitive dependency tree.

| Package | License or terms |
| --- | --- |
| amplify | Proprietary; [Fixstars Amplify Terms of Use](https://amplify.fixstars.com/en/termsofuse) |
| dimod | Apache-2.0; used by the repository-only classical sampler comparisons |
| dwave-neal | Apache-2.0; distribution providing the imported `neal` module |
| logomaker | MIT |
| matplotlib | Matplotlib License (BSD-compatible) |
| numpy | BSD-3-Clause |
| pandas | BSD-3-Clause |
| ptemcee | MIT; upstream is archived and unmaintained |
| rapidfuzz | MIT |
| scikit-learn | BSD-3-Clause |
| scipy | BSD-3-Clause; BLAS/LAPACK terms may also apply |
| seaborn | BSD-3-Clause |
| torch | BSD-3-Clause |

The `paper-benchmarks` extra in `pyproject.toml` installs `dimod`, `dwave-neal`,
and `ptemcee` for the archived classical-comparison scripts. The versions used
for the original comparisons were not recorded. Optional development
dependencies are also listed in `pyproject.toml`. Tools such as `pip-licenses`
or `pipdeptree` can be used to inspect an installed environment.

## Optional structural-feature executables

These executables support optional structural-feature workflows and are not
bundled or relicensed by RaptQA.

| Executable | Role | License or terms |
| --- | --- | --- |
| `capr` | Per-base structural-context probabilities | [CapR](https://github.com/fukunagatsu/CapR), MIT |
| `mlocarna` | Multiple structural alignment | [LocARNA](https://github.com/s-will/LocARNA), GPL-3.0 |
| `RNAalifold`, `RNAfold` | Consensus and single-sequence RNA folding | [ViennaRNA Package](https://www.tbi.univie.ac.at/RNA/), custom upstream license and redistribution terms |

The optional multiple-sequence-alignment (MSA) smoke pass uses `mlocarna`,
`RNAalifold`, and `RNAfold`. Versions of these tools used during the paper work
were not recorded.

## Solver platforms and services

RaptQA can submit QUBO problems to external systems. The repository does not
provide an account, access token, service plan, or computing allocation.

| System | Applicable terms |
| --- | --- |
| Fixstars Amplify SDK and Amplify AE | Fixstars terms and the user's plan or separate agreement |
| SQBM+ | Provider and access-program terms |
| Fujitsu Digital Annealer | Provider and access-program terms |
| Fujitsu local `Pyfjsvda` interface | Provider-distributed Python module; not available from the Python Package Index and not bundled by RaptQA |

The RaptQA artifact license can cover contributor-authored selection,
annotation, and arrangement of released outputs. It does not replace the terms
of the system used to generate them.

## Raw-data replay and archival figure conversion

The raw-data helper invokes `fasterq-dump` from the
[NCBI SRA Toolkit](https://github.com/ncbi/sra-tools). The toolkit carries the
NCBI public-domain notice, with separate terms for bundled third-party
components. The version used to prepare the released count tables was not
recorded.

The maintainer-only experimental-figure recovery script invokes
`emf2svg-conv` from [libemf2svg](https://github.com/kakwa/libemf2svg)
(GPL-2.0-only) and `rsvg-convert` from
[librsvg](https://gitlab.gnome.org/GNOME/librsvg) (LGPL-2.1-or-later). These
programs convert selected EMF graphics from the presentation source deck. The
source deck and converted PDFs are maintained with the manuscript materials
and are not bundled in this source repository. Quantitative SPR values are
available under `paper_results/source_data/spr/`. The converter versions used
for the manuscript figures were not recorded.

## Sequence data

Raw HT-SELEX records DRA009383, DRA009384, and DRA019577 are distributed by the
DDBJ Sequence Read Archive and are not relicensed by RaptQA. The artifact
license covers only contributor-authored processing, splits, annotations, and
other rights described in [DATA_LICENSE.md](DATA_LICENSE.md).
