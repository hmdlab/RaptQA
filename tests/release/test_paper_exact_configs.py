from __future__ import annotations

from pathlib import Path
import sys
import tomllib

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import launch_potts_pcd_paper_runs as dca_launcher
from selex_rbm.eval import EvaluationEngine, load_eval_config
from selex_rbm.preprocess.filtering import (
    filter_sequences,
    load_sequence_filter_config,
)
from selex_rbm.qubo.config import load_qubo_config


PAPER_EVAL_SINGLE_CHECKPOINTS = {
    dataset: Path(
        f"paper_results/models/{dataset}/single_beta/" "single_beta_checkpoint_epoch_19999.pth"
    )
    for dataset in ("RAPT1", "RAPT3", "RAPT4")
}

PAPER_QUBO_PROTOCOLS = {
    "qubo_rapt3.toml": {"mode": "sqbm", "weight_constraint": 1.0, "seed": 4321},
    "qubo_rapt4.toml": {"mode": "sqbm", "weight_constraint": 1.0, "seed": 4321},
    "qubo_rapt1.toml": {"mode": "sqbm", "weight_constraint": 2.0, "seed": 4321},
    "qubo_rapt1_fixstars.toml": {
        "mode": "fixstars",
        "weight_constraint": 1.0,
        "seed": 42,
    },
}

MEASURED_FIRST_TEN = {
    "filter_rapt3.toml": (
        "CGCAUGAUGAUCAAUUCGGGCAGCGACCGUCGUAUUAAAG",
        "GCUGUGUCUACGUCCGGAUUGGGGACCUGCACGGCCCAUG",
        "AAUAUUACGCCGCGAGCCUAUAUUCCAAGACUCCGCAACA",
        "ACAGAUAACGGGAGCAACGUAGUCUUCGCCAACCUUACGC",
        "CGCGUUAUGAUCAAUUAGGGCAGAGACCGUCGUAUUAAGG",
        "UGCAUUAUGAUCAAUUCGGGCAGCGACCGUCGAAUUAAGU",
        "CUGUAUCUACGCGAAACUGACCCCCGCCUGUACAGCAAGU",
        "UGCUUCAUGAUCAAUUAGGGCAGCGACCGUCGUAUUAACG",
        "UGCAUGAUCAUCAAUUAGGGCAGAGACCGUCGAAUUAAAG",
        "CACUUUAUGAUCAAUUCGGGCAGCGACCGUCGUAUCAAGG",
    ),
    "filter_rapt4.toml": (
        "GCCAAGGUUGCCGGCAGCCAAGGUUGCCGGGCCCC",
        "GCCAAGGUUGCCGGCAGCCAAGGUUGCCGGCUUGU",
        "GUCAAGGUUGCCGCCAGCCAAGGUUGCCGGACCGU",
        "GCCAAGGUUGCCGGCAGCCCAAGGUUGCCGGAUAC",
        "GCCAAGGUUGCCGCCAGCUCCAAGGUUGCCGGCCC",
        "GACAAGGUUGCCGCCAGCCAAGGUUGCCGGUCUAC",
        "GCAAGGUUGCCGCAGCUCAAGGCUGCCGGGCCCCC",
        "GCCAAGGUUGCCGACAGCCCAAGGUUGCCGGUCUG",
        "GCCAAGGUUGCCGGUAGCCAAGGUUGCCGGUGCAU",
        "GCCAAGGUUGCCGGCAGCCCAAGGCUGCCGGCCGA",
    ),
    "filter_rapt1_sqbm.toml": (
        "UUAGUAAAGUACGAGAGAUGUGGCACCGUA",
        "AACGGUAAACGUGCAAGCCUCGGUUACGUG",
        "GACUGAGAUUCUGAGGGUUCGACAGCGUUC",
        "AACAAUAUUUUUGUGCAAGCCUCAAACGAA",
        "AACAAUAAGAAUUUGGCAAGCCUCUGGCCA",
        "GGUAAAGAUUCUGAGGGUUCGCGUGACAUA",
        "AACGGUAACCGGGCAAGCCAUUGUAAGUCU",
        "AACGUAACAUUUUUGCACGCCACGAGCUCA",
        "GACAGAGAGUCUGAGGGUUCUCGUGACACA",
        "AACGUCCCAGUAGUUUGCCAGACUUGCAAG",
    ),
    "filter_rapt1_fixstars.toml": (
        "AACAGCAAGUCUGUGCAAGCCUCGUGCACG",
        "AACGGUAAACGUGCAAGCCUCACCCACCAC",
        "AACGGUCUACGUGCAAGCCUAUUUCCUAAC",
        "AACGGUAAACGUGCAAGCCUUGGUAACGUU",
        "AACAAUGCUAUUUUAAUGGUAUUGUGCAAG",
        "AACAACACGUUUGUGCAAGCCAUUGAAGCU",
        "UGUCACACUAUGGAAUCCAAGUAUGUCGUA",
        "AACAAUGUACAACAUGAUAUAUUGUGCAAG",
        "GAUUAGUUCUGGUUAAACUAGCACUUACUC",
        "AACAAUAAAAAUUGUGCAAGCCUUAGGCUC",
    ),
}


def _repository_toml_files() -> list[Path]:
    excluded = {".git", ".venv", "artifacts", "build", "dist"}
    return sorted(
        path
        for path in REPO_ROOT.rglob("*.toml")
        if not excluded.intersection(path.relative_to(REPO_ROOT).parts)
    )


@pytest.mark.parametrize(
    "config_path",
    _repository_toml_files(),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_every_repository_toml_is_parseable(config_path: Path) -> None:
    with config_path.open("rb") as handle:
        tomllib.load(handle)


@pytest.mark.parametrize("dataset", sorted(PAPER_EVAL_SINGLE_CHECKPOINTS))
def test_paper_eval_resolves_independent_single_checkpoint_and_seed(dataset: str) -> None:
    config_path = REPO_ROOT / "config" / "reference" / f"eval_{dataset.lower()}.toml"
    config = load_eval_config(config_path)
    resolved = EvaluationEngine(config)._resolve_config()

    expected_single = PAPER_EVAL_SINGLE_CHECKPOINTS[dataset]
    expected_multi = Path(f"paper_results/models/{dataset}/multi_beta/checkpoint_epoch_19999.pth")
    assert resolved.seed == 1234
    assert resolved.single_checkpoint == expected_single
    assert resolved.single_checkpoint != expected_multi
    assert (REPO_ROOT / expected_single).is_file()
    assert (REPO_ROOT / expected_multi).is_file()


@pytest.mark.parametrize("config_name", sorted(MEASURED_FIRST_TEN))
def test_paper_filters_reproduce_measured_first_ten_in_order(
    config_name: str, tmp_path: Path
) -> None:
    config_path = REPO_ROOT / "config" / "reference" / config_name
    config = load_sequence_filter_config(config_path)
    config.output_dir = tmp_path
    config.output_filename = f"{config_path.stem}.csv"

    output_path = filter_sequences(config)
    selected = pd.read_csv(output_path)

    assert tuple(selected["Sequence"].head(10)) == MEASURED_FIRST_TEN[config_name]


@pytest.mark.parametrize("dataset", ("rapt3", "rapt4"))
def test_integrin_and_hfgf9_filters_do_not_apply_novelty_exclusion(dataset: str) -> None:
    config = load_sequence_filter_config(
        REPO_ROOT / "config" / "reference" / f"filter_{dataset}.toml"
    )

    assert config.exclude_dist_zero is False


def test_rapt4_filter_reproduces_the_archived_sequence_and_solution_order(
    tmp_path: Path,
) -> None:
    config = load_sequence_filter_config(REPO_ROOT / "config" / "reference" / "filter_rapt4.toml")
    config.output_dir = tmp_path
    config.output_filename = "rapt4.csv"

    regenerated = pd.read_csv(filter_sequences(config))
    archived = pd.read_csv(REPO_ROOT / "paper_results" / "candidates" / "RAPT4_filtered_ed5.csv")

    columns = ["Solution_ID", "Sequence"]
    pd.testing.assert_frame_equal(regenerated[columns], archived[columns])


def test_rapt3_qubo_uses_shipped_paper_checkpoint_without_external_cache() -> None:
    config = load_qubo_config(REPO_ROOT / "config" / "reference" / "qubo_rapt3.toml")

    assert config.checkpoint_dir == Path("paper_results/models/RAPT3/multi_beta")
    assert config.epoch == 19999
    assert (REPO_ROOT / config.checkpoint_dir / "checkpoint_epoch_19999.pth").is_file()
    assert config.struct_features.enabled == []
    assert config.struct_features.cache_root in (None, "")


@pytest.mark.parametrize("config_name", PAPER_QUBO_PROTOCOLS)
def test_paper_qubo_configs_encode_external_solver_protocol(config_name: str) -> None:
    expected = PAPER_QUBO_PROTOCOLS[config_name]
    config = load_qubo_config(REPO_ROOT / "config" / "reference" / config_name)

    assert config.num_solves == 1_000
    assert config.solver.mode == expected["mode"]
    assert config.weight_constraint == expected["weight_constraint"]
    assert config.seed == expected["seed"]
    if expected["mode"] == "fixstars":
        assert config.solver.fixstars_solver == "CONSTRAINT"
        assert config.solver.fixstars_num_outputs == 0


def test_default_dca_target_map_is_self_contained_in_source_repository() -> None:
    target = dca_launcher.canonical_target_map(REPO_ROOT)["RAPT1"]

    assert target.data_dir == (REPO_ROOT / "selex_data/RAPT1/processed/counts").resolve()
    assert target.split_json == (REPO_ROOT / "selex_data/RAPT1/metadata/split_info.json").resolve()
    assert target.data_dir.is_relative_to(REPO_ROOT)
    assert target.split_json.is_relative_to(REPO_ROOT)
