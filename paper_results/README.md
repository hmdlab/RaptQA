# Paper Results

Pre-computed results for reproducing figures and tables in the RaptQA manuscript.

## Directory Structure

```
paper_results/
├── models/
│   ├── RAPT3/           # Integrin αVβ3 (40 nt)
│   │   ├── multi_beta/  # Multi-β RBM checkpoint (main model)
│   │   └── single_beta/ # Single-β baseline
│   └── RAPT4/           # hFGF9 (35 nt)
│       ├── multi_beta/
│       └── single_beta/
├── generated/           # QUBO solver outputs (SQBM+)
│   └── RAPT*_qubo_solutions_*.csv
├── candidates/          # Edit-distance filtered candidates
│   └── RAPT*_filtered_ed5.csv
├── benchmarks/          # Solver comparison data
│   ├── RAPT*_rank_curve_merged.csv
│   └── table_min_energy_by_dataset.csv
└── SHA256SUMS.txt       # Checksums for integrity verification
```

## Model Parameters

| Dataset | Target | D | H_E | Rounds |
|---------|--------|---|-----|--------|
| RAPT3 | Integrin αVβ3 | 40 | 160 | 4 (R3–R6) |
| RAPT4 | hFGF9 | 35 | 140 | 6 (R1–R6) |

Hidden units per RBM layer: H = 4 × D.

> **Note:** the `config_input_snapshot.toml` / `config_resolved.toml` files under
> `models/` record the original training runs and reference a `data/…` path layout.
> To re-run training/evaluation, use the `config/reference/*.toml` files (which
> reference the shipped `selex_data/…` paths). See `docs/REPRODUCTION.md`.

## Quick Usage

```python
import torch, pandas as pd

# Load trained model
ckpt = torch.load("paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth",
                   map_location="cpu", weights_only=False)

# Load candidate sequences
df = pd.read_csv("paper_results/candidates/RAPT3_filtered_ed5.csv")
```

## Integrity Check

```bash
cd paper_results && sha256sum -c SHA256SUMS.txt
```
