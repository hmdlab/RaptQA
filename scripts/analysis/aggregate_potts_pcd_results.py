#!/usr/bin/env python3
"""Aggregate Potts PCD 10-seed evaluation results."""
import json
import sys
from pathlib import Path

import numpy as np


SEEDS = [123, 456, 789, 1337, 4242, 9001, 10007, 16180339, 27182818, 31415926]


def main():
    base_dir = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/paper_reinforce_20260303/potts_pcd")
    )
    dataset = sys.argv[2] if len(sys.argv) > 2 else "rapt3"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20000

    recons = []
    nlls = []
    per_seed = {}

    for seed in SEEDS:
        result_path = base_dir / f"{dataset}_seed{seed}_ep{epochs}" / "eval_result.json"
        if not result_path.exists():
            print(f"  MISSING: {result_path}")
            continue
        r = json.loads(result_path.read_text())
        recon = r["test_recon"]
        nll = r["nll_per_nt_mean"]
        recons.append(recon)
        nlls.append(nll)
        per_seed[seed] = {"test_recon": recon, "nll_per_nt": nll}
        print(f"  seed={seed}: recon={recon:.4f}, NLL/nt={nll:.4f}")

    if not recons:
        print("No results found!")
        return

    summary = {
        "model": "Potts DCA (PCD)",
        "n_seeds": len(recons),
        "test_recon_mean": float(np.mean(recons)),
        "test_recon_std": float(np.std(recons, ddof=1)),
        "nll_per_nt_mean": float(np.mean(nlls)),
        "nll_per_nt_std": float(np.std(nlls, ddof=1)),
        "per_seed": per_seed,
    }

    out_dir = base_dir / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "potts_pcd_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Potts PCD (10-seed) ===")
    print(f"  test_recon: {summary['test_recon_mean']:.4f} ± {summary['test_recon_std']:.4f}")
    print(f"  NLL/nt:     {summary['nll_per_nt_mean']:.4f} ± {summary['nll_per_nt_std']:.4f}")


if __name__ == "__main__":
    main()
