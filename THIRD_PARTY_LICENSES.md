# Third-Party Licenses

This repository does not vendor third-party Python packages or external
bioinformatics tools. Each dependency keeps its own license and terms. If you
redistribute an environment, wheelhouse, container image, or binary bundle that
includes those dependencies, include their license files and notices.

The table below records the direct dependencies declared in `pyproject.toml`
and the license metadata observed in the current development environment.
Transitive dependencies are not exhaustively listed here.

## Runtime Python Dependencies

| Package | Observed license metadata | Notes |
| --- | --- | --- |
| `amplify` | `LicenseRef-Fixstars-Amplify-SDK-2023-03-17` | Proprietary Fixstars Amplify SDK terms. SQBM/Amplify-backed runs require a user-supplied token and may require a paid or separate plan for non-evaluation use. |
| `logomaker` | MIT | Include the MIT notice when bundling the package. |
| `matplotlib` | Matplotlib license / PSF-style classifier | Also bundles or references font and optional component licenses in some distributions. |
| `numpy` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | Preserve NumPy and bundled component notices when redistributing binaries. |
| `pandas` | BSD-3-Clause | Preserve the pandas license notice. |
| `rapidfuzz` | MIT | Preserve the license notice. |
| `scikit-learn` | BSD-3-Clause | Preserve the `COPYING` file when redistributing. |
| `scipy` | BSD-style SciPy license | Binary distributions can include BLAS/LAPACK and compiler runtime notices. |
| `seaborn` | BSD-3-Clause classifier | Preserve the license notice. |
| `statsmodels` | BSD | Preserve `LICENSE.txt` and any notices. |
| `torch` | BSD-3-Clause | Preserve the PyTorch `LICENSE` and `NOTICE` files. |
| `tqdm` | `MPL-2.0 AND MIT` | Preserve the `LICENCE` file; note the MPL component when bundling. |

## Development And CI Dependencies

| Package | Observed license metadata | Notes |
| --- | --- | --- |
| `black` | MIT | Development formatter. |
| `mypy` | MIT | Type checker; includes typeshed license files. |
| `pytest` | MIT | Test runner. |
| `python-louvain` | BSD | Used by graph/clustering tests. |
| `ruff` | MIT | Linter. |
| `setuptools` | MIT | Build backend dependency. |
| `wheel` | MIT | Build dependency. |

## Optional External Tools

Some structural-feature workflows can call separately installed command-line
tools or containers, including ViennaRNA/RNAfold, CapR, MAFFT, LocARNA,
MLocARNA, MMseqs2, Complet+, FASTAptamerR, GraphClust2, RNAscClust,
LinearTurboFold, and related wrappers. These tools are not included in this
repository and are not covered by this repository's CC BY-NC 4.0 license.
Install and redistribute them only under their own licenses.

## Solver Services

The simulated QUBO backend does not need external credentials. SQBM or other
Amplify-backed modes use the third-party Amplify service and SDK. Tokens must
be supplied by environment variables and are not stored in this repository.

## Full License Trees

Before publishing binary artifacts or container images, generate a complete
license inventory from the exact environment, for example with `pip-licenses`,
`pipdeptree`, your container scanner, or the package manager used to build the
image.
