from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tomllib

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import launch_potts_pcd_paper_runs as dca_launcher
from selex_rbm.eval import EvaluationEngine, load_eval_config
from selex_rbm.eval.services import (
    dataset_read_count_threshold_sequences,
    load_split_artifacts,
)
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.preprocess.filtering import (
    filter_sequences,
    load_sequence_filter_config,
)
from selex_rbm.qubo.config import load_qubo_config

PAPER_EVAL_SINGLE_CHECKPOINTS = {
    "RAPT1": Path(
        "paper_results/models/RAPT1/model_comparison_seed27182818/"
        "single_beta/single_beta_checkpoint_epoch_19999.pth"
    ),
    **{
        dataset: Path(
            f"paper_results/models/{dataset}/single_beta/" "single_beta_checkpoint_epoch_19999.pth"
        )
        for dataset in ("RAPT3", "RAPT4")
    },
}

PAPER_EVAL_MULTI_CHECKPOINTS = {
    "RAPT1": Path(
        "paper_results/models/RAPT1/model_comparison_seed27182818/"
        "multi_beta/checkpoint_epoch_19999.pth"
    ),
    **{
        dataset: Path(f"paper_results/models/{dataset}/multi_beta/checkpoint_epoch_19999.pth")
        for dataset in ("RAPT3", "RAPT4")
    },
}

PAPER_EVAL_CHECKPOINT_SHA256 = {
    "RAPT1": (
        "073d198c535c2199689f7df40f05d12f63628420cf1f7d31d0cc4b9775bf3ac8",
        "0eabc2472b8ad42b9d55757b1e7e6ca746f47846bd24a78b661938c4647b6019",
    ),
    "RAPT3": (
        "b22cbe6855cccde574a12a1601bec95a432be3a00c950250004c4df76f2a133b",
        "9760ce75382d4337939eeda0a75f0508d8ae7f08032c268af7f39b5e538167d2",
    ),
    "RAPT4": (
        "204986ca110e97674086fab2e4fd16cde84655ebe802f6b2a844305f6bfe6daf",
        "c08712e8db0b0cf2377763c0f2b526768c19cb18795504abbd63f423f2eae791",
    ),
}

PAPER_NLL_COHORT_SIZES = {"RAPT1": 58, "RAPT3": 69, "RAPT4": 79}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    expected_multi = PAPER_EVAL_MULTI_CHECKPOINTS[dataset]
    expected_multi_sha, expected_single_sha = PAPER_EVAL_CHECKPOINT_SHA256[dataset]
    assert resolved.seed == 1234
    assert resolved.reset_rng_per_model is True
    assert resolved.output_dir == Path(f"artifacts/eval_reference/{dataset}_rc5")
    assert resolved.single_checkpoint == expected_single
    assert resolved.checkpoint_dir == expected_multi.parent
    assert (REPO_ROOT / expected_single).is_file()
    assert (REPO_ROOT / expected_multi).is_file()
    assert _sha256(REPO_ROOT / expected_multi) == expected_multi_sha
    assert _sha256(REPO_ROOT / expected_single) == expected_single_sha


@pytest.mark.parametrize("dataset", sorted(PAPER_NLL_COHORT_SIZES))
def test_paper_eval_uses_canonical_rc5_fixed_test_cohort(
    dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import selex_rbm.data as data_module

    monkeypatch.setattr(data_module, "_CACHE_THRESHOLD", sys.maxsize)
    config_path = REPO_ROOT / "config" / "reference" / f"eval_{dataset.lower()}.toml"
    config = load_eval_config(config_path)
    dataset_obj = RnaSeqBetaDataset(str(REPO_ROOT / config.data_dir))
    split = load_split_artifacts(dataset_obj, REPO_ROOT / config.split_json)
    final_beta = dataset_obj.get_num_betas() - 1
    final_test = [
        idx for idx in split.test_indices if dataset_obj.get_full_record(idx)[1] == final_beta
    ]

    assert config.read_count_threshold == 5
    selected = dataset_read_count_threshold_sequences(
        dataset_obj,
        final_test,
        read_count_threshold=config.read_count_threshold,
        frequency_already_log=False,
    )
    assert len(selected) == PAPER_NLL_COHORT_SIZES[dataset]
    released = pd.read_csv(
        REPO_ROOT / "paper_results/source_data/rbm/per_sequence" / f"{dataset}_rc5.csv"
    )
    assert [entry[0] for entry in selected] == released["dataset_index"].tolist()
    assert [entry[1] for entry in selected] == released["sequence"].tolist()
    assert [entry[2] for entry in selected] == released["read_count"].tolist()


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


def test_rapt1_qubo_continues_to_use_design_checkpoint() -> None:
    config = load_qubo_config(REPO_ROOT / "config/reference/qubo_rapt1.toml")
    checkpoint = REPO_ROOT / config.checkpoint_dir / "checkpoint_epoch_19999.pth"

    assert config.checkpoint_dir == Path("paper_results/models/RAPT1/multi_beta")
    assert _sha256(checkpoint) == (
        "9c19024574dec48737331157013c1c6bfd13b0660ab2edb340f05860ca0c73f5"
    )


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
