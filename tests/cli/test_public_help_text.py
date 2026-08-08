from __future__ import annotations

import re

from selex_rbm.cli import eval as eval_cli
from selex_rbm.cli import qubo as qubo_cli
from selex_rbm.cli import sample as sample_cli
from selex_rbm.cli import train as train_cli


def _normalised_help(parser) -> str:
    text = " ".join(parser.format_help().split())
    return re.sub(r"(?<=\w)- (?=\w)", "-", text)


def test_eval_help_uses_scientific_terms_instead_of_legacy_flags() -> None:
    help_text = _normalised_help(eval_cli._build_parser())

    assert "negative log-likelihood (NLL)" in help_text
    assert "annealed importance sampling (AIS)" in help_text
    assert "enrichment-associated E component" in help_text
    assert "background G component" in help_text
    assert "appends '_Eonly'" in help_text
    assert "does not change the evaluation calculation" in help_text
    for legacy_term in ("IGNORE_G", "DO_W", "DO_UW", "COMPUTE_AIS"):
        assert legacy_term not in help_text


def test_sample_help_describes_the_two_scientific_components() -> None:
    help_text = _normalised_help(sample_cli._build_parser())

    assert "enrichment-associated E component" in help_text
    assert "background G component" in help_text
    assert "BetaPotts" not in help_text


def test_structural_feature_help_explains_format_and_provenance() -> None:
    help_text = _normalised_help(train_cli._build_parser())

    assert ">id, RNA-sequence, and dot-bracket-structure records" in help_text
    assert "AptamerRunner output" in help_text
    assert "does not change file parsing" in help_text


def test_qubo_help_matches_constraint_and_annotation_semantics() -> None:
    help_text = _normalised_help(qubo_cli._build_parser())

    assert "using local or remote backends" in help_text
    assert "Scale factor kappa" in help_text
    assert "one-hot and hidden-unit constraint penalties" in help_text
    assert "0 disables this constraint" in help_text
    assert "used only for nearest-neighbour annotation" in help_text
    assert "-1 selects the final round" in help_text
