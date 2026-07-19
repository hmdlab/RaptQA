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
| logomaker | MIT |
| matplotlib | Matplotlib License (BSD-compatible) |
| numpy | BSD-3-Clause |
| pandas | BSD-3-Clause |
| rapidfuzz | MIT |
| scikit-learn | BSD-3-Clause |
| scipy | BSD-3-Clause; BLAS/LAPACK terms may also apply |
| seaborn | BSD-3-Clause |
| torch | BSD-3-Clause |

Optional development dependencies are listed in `pyproject.toml`. Tools such as
`pip-licenses` or `pipdeptree` can be used to inspect a concrete environment.

## Solver platforms and services

RaptQA can submit QUBO problems to external systems. The repository does not
provide an account, access token, service plan, or computing allocation.

| System | Applicable terms |
| --- | --- |
| Fixstars Amplify SDK and Amplify AE | Fixstars terms and the user's plan or separate agreement |
| SQBM+ | Provider and access-program terms |
| Fujitsu Digital Annealer | Provider and access-program terms |

The RaptQA artifact license can cover contributor-authored selection,
annotation, and arrangement of released outputs. It does not replace the terms
of the system used to generate them.

## Sequence data

Raw HT-SELEX records DRA009383, DRA009384, and DRA019577 are distributed by the
DDBJ Sequence Read Archive and are not relicensed by RaptQA. The artifact
license covers only contributor-authored processing, splits, annotations, and
other rights described in [DATA_LICENSE.md](DATA_LICENSE.md).
