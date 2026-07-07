# Configuration Files

TOML configuration files for RaptQA experiments.

## Directory Layout

| Directory | Purpose |
|-----------|---------|
| `reference/` | Production and analysis configs for RAPT3, RAPT4, and toy data |
| `tests/` | CI and smoke-test configs (minimal epochs, small batches) |
| `templates/` | Fully annotated master template (`default_config.toml`) |

## Reference Configs

### Training

| File | Description |
|------|-------------|
| `rapt3_prod.toml` | RAPT3 full training (20k epochs), used for paper results |
| `rapt3_main_1000.toml` | RAPT3, 1000 epochs (quick verification) |
| `rapt3_main_1000_fast.toml` | Lightweight diagnostic variant |
| `rapt3_main_200.toml` | RAPT3, 200 epochs (regression check) |
| `rapt3_main_200_heavy.toml` | 200 epochs with detailed logging |
| `rapt3_single_beta.toml` | Single-β baseline workflow |
| `rapt4_main.toml` | RAPT4 full training (20k epochs), used for paper results |

### Evaluation

| File | Description |
|------|-------------|
| `eval_rapt3.toml` | RAPT3 evaluation with AIS log-likelihood |
| `eval_rapt4.toml` | RAPT4 evaluation with AIS log-likelihood |
| `eval_toy.toml` | Toy data evaluation (AIS disabled) |

### QUBO

| File | Description |
|------|-------------|
| `qubo_rapt3.toml` | RAPT3 QUBO generation (default: simulator) |
| `qubo_rapt4.toml` | RAPT4 QUBO generation (default: simulator) |
| `qubo_toy.toml` | Toy data QUBO smoke test |

### Candidate Filtering

| File | Description |
|------|-------------|
| `filter_rapt4.toml` | Edit-distance diversity filter; reproduces `RAPT4_filtered_ed5.csv` bit-for-bit |
| `filter_rapt3.toml` | Filters the ranked SQBM pool; reproduces ~98/100 candidates (see `docs/REPRODUCTION.md`) |

### Sampling

| File | Description |
|------|-------------|
| `rapt3_sampling.toml` | Gibbs / annealing sampling |

## Creating New Configs

Start from `templates/default_config.toml`, which documents every option:

```bash
cp config/templates/default_config.toml config/my_experiment.toml
# Edit [data], [model], [pretrain], [main], [qubo], [runtime] sections
raptqa-train --config config/my_experiment.toml
```

## Test Configs

Configs in `tests/` are used by the automated test suite and serve as minimal
working examples. They use `selex_data/toy_data_10/` or small RAPT3 subsets.
