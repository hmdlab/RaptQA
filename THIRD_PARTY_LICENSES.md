# Third-Party Licenses

This project depends on third-party Python packages. Each package retains its
original license. When redistributing binaries, source archives, or Docker
images that include these packages, you must provide the corresponding license
texts and comply with their terms.

| Package | License | Notes |
| --- | --- | --- |
| amplify | Proprietary (Fixstars Amplify Terms of Use) | Free tier restricted to evaluation, education, and non-production use. Commercial use requires a paid plan. |
| logomaker | MIT License | Include the MIT notice when bundling the package. |
| matplotlib | Matplotlib License (BSD-compatible) | License text available in the Matplotlib source distribution. |
| numpy | BSD-3-Clause | Include the NumPy copyright/license notice. |
| pandas | BSD-3-Clause | Redistribution must retain the license notice. |
| rapidfuzz | MIT License | Attribution required when redistributed. |
| scikit-learn | BSD-3-Clause | Keep the LICENSE file bundled with scikit-learn. |
| scipy | BSD-3-Clause | Also references BLAS/LAPACK licenses when applicable. |
| seaborn | BSD-3-Clause | License text ships with the package. |
| statsmodels | BSD-3-Clause | Retain the NOTICE and LICENSE files if distributed. |
| torch | BSD-3-Clause | Preserve Meta Platforms, Inc. copyright notice. |
| tqdm | MIT License | Bundle the MIT notice when redistributing. |

Additional dependencies listed in `pyproject.toml` may bring in their own
transitive licenses. Consult `pip-licenses` or `pipdeptree` for a full tree when
preparing binary distributions.
