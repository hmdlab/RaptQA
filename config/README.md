# Configuration index

RaptQA uses command-specific TOML files. Run all reference commands from the
repository root because paths are repository-relative.

| Directory | Role |
| --- | --- |
| `reference/` | Paper protocols and supported analysis examples |
| `tests/` | Small CI, regression, and smoke-test protocols |
| `templates/` | Annotated training template |

## Training

| File | Protocol |
| --- | --- |
| `rapt1_prod.toml` | TG2 design model, 20,000 epochs, seed 27182818 |
| `rapt3_prod.toml` | Integrin αVβ3 paper model, 20,000 epochs |
| `rapt3_main_1000.toml` | Shorter Integrin verification run |
| `rapt4_main.toml` | hFGF9 paper model, 20,000 epochs |

The independent final-round single-beta baselines are trained with
`scripts/analysis/train_single_beta.py`, rather than a training TOML. The
uniform ten-seed Potts baseline trained by persistent contrastive divergence
(PCD) is defined by
`scripts/analysis/launch_potts_pcd_paper_runs.py`. Exact commands and settings
are in [docs/REPRODUCTION.md](../docs/REPRODUCTION.md).

## Evaluation

The representative evaluations report per-nucleotide negative log-likelihood
(NLL) estimated by annealed importance sampling (AIS) on the final-round cohort
from the fixed validation split. “Raw read count ≥ 5” means that every evaluated
sequence has at least five reads in that round.

| File | Protocol |
| --- | --- |
| `eval_rapt1.toml` | TG2 representative AIS-estimated NLL (fixed validation, final round, raw read count ≥ 5) |
| `eval_rapt3.toml` | Integrin representative AIS-estimated NLL (fixed validation, final round, raw read count ≥ 5) |
| `eval_rapt4.toml` | hFGF9 representative AIS-estimated NLL (fixed validation, final round, raw read count ≥ 5) |
| `eval_toy.toml` | Toy evaluation with AIS disabled |

## QUBO

| File | Protocol |
| --- | --- |
| `qubo_rapt1.toml` | TG2 SQBM+ (`kappa=2.0`, 1,000 solves) |
| `qubo_rapt1_fixstars.toml` | TG2 Fixstars (`kappa=1.0`, constraint solver) |
| `qubo_rapt3.toml` | Integrin SQBM+, 1,000 solves |
| `qubo_rapt4.toml` | hFGF9 SQBM+, 1,000 solves |
| `qubo_toy.toml` | Local simulated-solver example |

The paper protocols require the corresponding remote-solver credentials. The
[reproduction guide](../docs/REPRODUCTION.md#5-export-or-solve-the-qubos)
documents remote runs and credential-free local smoke overrides.

## Candidate filtering

| File | Output or selection rule |
| --- | --- |
| `filter_rapt1_sqbm.toml` | 100 TG2 SQBM+ candidates after exact-match and pairwise-distance filtering |
| `filter_rapt1_fixstars.toml` | 100 TG2 Fixstars candidates after pairwise-distance filtering |
| `filter_rapt3.toml` | Ten Integrin SPR-tested candidates in paper order (`RAPT3_spr_tested_candidates.csv`) |
| `filter_rapt4.toml` | Twelve filtered hFGF9 candidates in paper order; the first ten were measured by SPR |

Novelty filtering is protocol-specific. The reproduction guide records which
groups exclude exact matches to observed sequences and which report distance
only after selection.

## Sampling

`rapt3_sampling.toml` is the reference Gibbs/annealing sampling protocol.

## Creating a configuration

Start a training experiment from the annotated template:

```bash
cp config/templates/default_config.toml config/my_experiment.toml
raptqa-train --config config/my_experiment.toml
```

Evaluation, QUBO, sampling, and filtering use different schemas; copy the
nearest file in `reference/` for those commands. Unknown primary training keys
are rejected to catch spelling errors. Test-only and diagnostic protocols
belong in `config/tests/`, not `config/reference/`.
