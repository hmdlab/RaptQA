from __future__ import annotations

from pathlib import Path

import pytest

from selex_rbm.qubo.config import QuboRunConfig, SolverConfig, serialise_qubo_config
from selex_rbm.qubo.engine import QuboEngine


@pytest.mark.parametrize(
    "mode, env_var",
    [
        ("sqbm", "AMPLIFY_TOKEN_SQBM"),
        ("fixstars", "AMPLIFY_TOKEN_FIXSTARS"),
        ("fujitsu-da4", "AMPLIFY_TOKEN_FUJITSU_DA"),
    ],
)
def test_resolve_config_uses_environment_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, env_var: str
) -> None:
    monkeypatch.delenv("AMPLIFY_TOKEN", raising=False)
    monkeypatch.delenv("AMPLIFY_TOKEN_SQBM", raising=False)
    monkeypatch.delenv("AMPLIFY_TOKEN_FIXSTARS", raising=False)
    monkeypatch.delenv("AMPLIFY_TOKEN_FUJITSU_DA", raising=False)
    monkeypatch.delenv("AMPLIFY_TOKEN_DA", raising=False)

    token_value = f"token-for-{mode}"
    monkeypatch.setenv(env_var, token_value)

    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
        solver=SolverConfig(mode=mode, token=None),
    )

    engine = QuboEngine(cfg)
    resolved = engine._resolve_config()

    assert resolved.solver.token == token_value
    assert resolved.solver.token_source == f"env:{env_var}"


def test_resolve_config_raises_when_missing_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in ("AMPLIFY_TOKEN", "AMPLIFY_TOKEN_SQBM", "AMPLIFY_TOKEN_FIXSTARS"):
        monkeypatch.delenv(var, raising=False)

    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
        solver=SolverConfig(mode="sqbm", token=None),
    )

    engine = QuboEngine(cfg)
    with pytest.raises(ValueError):
        engine._resolve_config()


def test_serialise_qubo_config_masks_environment_token(tmp_path: Path) -> None:
    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
    )
    cfg.solver.mode = "sqbm"
    cfg.solver.token = "super-secret"
    cfg.solver.token_source = "env:AMPLIFY_TOKEN_SQBM"

    payload = serialise_qubo_config(cfg)

    assert payload["solver"]["token"] == "<env:AMPLIFY_TOKEN_SQBM>"
    assert payload["solver"].get("token_source") == "env:AMPLIFY_TOKEN_SQBM"


@pytest.mark.parametrize(
    "token_source, expected",
    [
        ("config", "<config:redacted>"),
        (None, "<redacted>"),
    ],
)
def test_serialise_qubo_config_masks_non_environment_token(
    tmp_path: Path, token_source: str | None, expected: str
) -> None:
    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
    )
    cfg.solver.mode = "sqbm"
    cfg.solver.token = "test-config-token"
    cfg.solver.token_source = token_source

    payload = serialise_qubo_config(cfg)

    assert payload["solver"]["token"] == expected
    assert "test-config-token" not in repr(payload)


def test_resolve_config_allows_local_da_without_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in (
        "AMPLIFY_TOKEN",
        "AMPLIFY_TOKEN_SQBM",
        "AMPLIFY_TOKEN_FIXSTARS",
        "AMPLIFY_TOKEN_FUJITSU_DA",
        "AMPLIFY_TOKEN_DA",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
        solver=SolverConfig(mode="fujitsu-da-local", token=None),
    )

    engine = QuboEngine(cfg)
    resolved = engine._resolve_config()

    assert resolved.solver.token is None
