# RaptQA architecture

This page summarizes the `selex_rbm` package for developers and advanced
users. For executable paper protocols, use
[REPRODUCTION.md](REPRODUCTION.md).

## Package map

| Module | Responsibility | Main interface |
| --- | --- | --- |
| `selex_rbm/models.py` | Multi- and single-temperature RBMs | `MultiTemperatureRBM`, `SingleTemperatureRBM` |
| `selex_rbm/data/` | Count-table loading, fixed splits, and caching | `RnaSeqBetaDataset` |
| `selex_rbm/training/` | PCD training and checkpoint output | `Trainer`, `run_training` |
| `selex_rbm/eval/` | Reconstruction and AIS likelihood evaluation | `EvaluationEngine` |
| `selex_rbm/qubo/` | QUBO construction, export, solving, and filtering | `QuboProblem`, `QuboEngine` |
| `selex_rbm/analysis/` | Hidden-unit and enrichment analyses | analysis functions |
| `selex_rbm/baselines/` | Potts DCA baseline | `potts_dca`, `potts_dca_ais` |
| `selex_rbm/preprocess/` | FASTQ extraction and count-table preparation | preprocessing subcommands |
| `selex_rbm/cli/` | Installed command-line entry points | `train`, `eval`, `qubo`, `preprocess`, `sample` |

## Command-line interfaces

Training, evaluation, QUBO, and sampling commands accept TOML configuration
files. Preprocessing provides task-specific subcommands.

```bash
raptqa-train      --config <training.toml>
raptqa-eval       --config <evaluation.toml>
raptqa-qubo       --config <qubo.toml>
raptqa-sample     --config <sampling.toml>
raptqa-preprocess <subcommand>
```

The files in `config/reference/` define the paper and analysis protocols;
`config/tests/` contains small CI examples. See the
[configuration index](../config/README.md) before adapting a protocol.

## Multi-temperature RBM

`MultiTemperatureRBM` combines two latent components:

- The enrichment-associated component has visible bias `b_v`, hidden bias
  `b_h`, and weights `W`. Its fields are scaled by the inverse temperature for
  each selection round.
- The baseline-round component has visible bias `c_v`, hidden bias `b_ht`, and
  weights `U`. It represents the baseline distribution, which can include
  library composition and effects already present at that round.

The inverse temperatures are learned under a monotonicity constraint.
Marginalizing both hidden layers yields the round-conditioned free energy
implemented by `MultiTemperatureRBM.free_energy`. Training uses Persistent
Contrastive Divergence with block Gibbs sampling.

The paper models combine AdamW weight decay with a hidden-unit-wise squared
`L1` penalty,
`sum_mu (sum_jq |W_jqmu|)^2`. This is distinct from an `L2,1` group-lasso
penalty.

## QUBO representation

The QUBO layer represents each position-nucleotide pair with a binary variable
and applies a quadratic penalty to the one-hot constraint. Fitness-side hidden
units are explicit binary variables, so the exported joint RBM energy is
quadratic without approximating the marginalized softplus term.

The same coefficient table can be exported independently of the solver. RaptQA
provides a local simulated backend and adapters for the remote backends used in
the study; provider credentials and terms remain external to the package.

## Configuration schemas

The command schemas are separate by design:

- Training: `[runtime]`, `[data]`, `[pretrain]`, `[main]`, plus optional
  `[outputs]` and `[hparams]`.
- Evaluation: `[paths]`, `[evaluation]`, `[ais]`, and `[runtime]`.
- QUBO: problem fields, `[solver]`, and optional annotations.
- Sampling: the flat schema illustrated by
  `config/reference/rapt3_sampling.toml`.

Use `config/templates/default_config.toml` as an annotated training template;
copy the corresponding reference file for other commands. All paths in the
reference files are resolved from the repository root.

## Related documentation

- [Paper reproduction](REPRODUCTION.md)
- [Configuration index](../config/README.md)
- [Released artifact inventory](../paper_results/README.md)
