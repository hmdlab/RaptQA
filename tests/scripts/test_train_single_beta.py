from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "train_single_beta.py"
SPEC = importlib.util.spec_from_file_location("raptqa_train_single_beta", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
train_single_beta = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = train_single_beta
SPEC.loader.exec_module(train_single_beta)


@pytest.mark.parametrize(
    ("round_arg", "num_rounds", "expected"),
    [("final", 9, 8), ("last", 9, 8), ("first", 9, 0), ("0", 9, 0), ("4", 9, 4)],
)
def test_resolve_round_index_characterization(
    round_arg: str, num_rounds: int, expected: int
) -> None:
    assert train_single_beta._resolve_round_index(round_arg, num_rounds) == expected


def test_resolve_round_index_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        train_single_beta._resolve_round_index("9", 9)


def test_single_beta_parser_preserves_paper_defaults() -> None:
    parser = train_single_beta._build_parser()
    args = parser.parse_args(["--data-dir", "counts", "--output-dir", "results"])

    assert args.round_arg == "final"
    assert args.epochs == 20_000
    assert args.batch_size == 65_536
    assert args.cd_k == 2
    assert args.lr == 1e-4
    assert args.weight_decay == 0.01
    assert args.adam_beta1 == 0.9
    assert args.adam_beta2 == 0.999
    assert args.hidden_factor == 4
    assert args.l1_square_lambda == 0.001
    assert args.sample_multiplier == 5
    assert args.counts_are_log is False
