from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, Iterator

import pytest

from selex_rbm.serialization import load_tensor_payload

REPO_ROOT = Path(__file__).resolve().parents[2]

_LITERAL_CREDENTIAL_RE = re.compile(
    r"""(?im)^\s*["']?(?P<key>api[-_]?key|access[-_]?token|auth[-_]?token|token|"""
    r"""password|secret(?:[-_]?key)?|private[-_]?key)["']?\s*[:=]\s*"""
    r"""["'](?P<value>[^"'\r\n]+)["']"""
)
_PROVIDER_CREDENTIAL_RES = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
)
_PRIVATE_KEY_HEADERS = tuple(
    f"-----BEGIN {kind}PRIVATE KEY-----" for kind in ("", "RSA ", "EC ", "DSA ", "OPENSSH ")
)


def _tracked_files() -> list[Path]:
    if (REPO_ROOT / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
        )
        if result.returncode == 0:
            return [
                REPO_ROOT / Path(raw_path.decode("utf-8"))
                for raw_path in result.stdout.split(b"\0")
                if raw_path
            ]

    # Release checks also run from a fresh git archive, where .git is absent.
    return sorted(path for path in REPO_ROOT.rglob("*") if path.is_file() and not path.is_symlink())


def test_tracked_files_fall_back_to_archive_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_file = tmp_path / "config" / "example.toml"
    archive_file.parent.mkdir()
    archive_file.write_text('[solver]\nmode = "simulator"\n', encoding="utf-8")

    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)

    assert _tracked_files() == [archive_file]


def _is_placeholder_credential(value: str) -> bool:
    stripped = value.strip()
    lowered = stripped.lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return (
        not stripped
        or lowered.startswith(("env:", "${", "$", "<"))
        or normalized
        in {
            "token",
            "secret",
            "super-secret",
            "dummy",
            "example",
            "placeholder",
            "changeme",
            "redacted",
        }
        or normalized.startswith(
            (
                "test-",
                "dummy-",
                "example-",
                "placeholder-",
                "replace-",
                "your-",
                "fake-",
                "mock-",
                "not-a-real-",
            )
        )
    )


def test_literal_credential_matcher_distinguishes_test_placeholders() -> None:
    synthetic_assignment = 'token = "' + "opaque-runtime-value" + '"'
    match = _LITERAL_CREDENTIAL_RE.search(synthetic_assignment)

    assert match is not None
    assert not _is_placeholder_credential(match.group("value"))
    assert _is_placeholder_credential("TOKEN")
    assert _is_placeholder_credential("super-secret")


def test_tracked_text_files_do_not_contain_literal_credentials() -> None:
    findings: list[str] = []

    for path in _tracked_files():
        try:
            payload = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        relative_path = path.relative_to(REPO_ROOT).as_posix()
        for match in _LITERAL_CREDENTIAL_RE.finditer(payload):
            if not _is_placeholder_credential(match.group("value")):
                line_number = payload.count("\n", 0, match.start()) + 1
                findings.append(
                    f"{relative_path}:{line_number}: non-placeholder literal assigned to "
                    f"{match.group('key')}"
                )

        for header in _PRIVATE_KEY_HEADERS:
            offset = payload.find(header)
            if offset >= 0:
                line_number = payload.count("\n", 0, offset) + 1
                findings.append(f"{relative_path}:{line_number}: private-key header")

        for credential_re in _PROVIDER_CREDENTIAL_RES:
            match = credential_re.search(payload)
            if match:
                line_number = payload.count("\n", 0, match.start()) + 1
                findings.append(f"{relative_path}:{line_number}: provider credential pattern")

    assert not findings, "Potential tracked credentials found (values suppressed):\n" + "\n".join(
        findings
    )


def _public_metadata_files() -> list[Path]:
    model_files = [
        path
        for path in (REPO_ROOT / "paper_results" / "models").rglob("*")
        if path.is_file() and path.suffix in {".json", ".toml"}
    ]
    split_files = list((REPO_ROOT / "selex_data").glob("RAPT*/metadata/*.json"))
    return sorted(model_files + split_files)


@pytest.mark.parametrize(
    "metadata_path",
    _public_metadata_files(),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_public_metadata_does_not_expose_local_absolute_paths(metadata_path: Path) -> None:
    payload = metadata_path.read_text(encoding="utf-8")
    assert "/home/" not in payload
    assert "/Users/" not in payload


def _nested_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _nested_strings(key)
            yield from _nested_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nested_strings(item)


@pytest.mark.parametrize(
    "checkpoint_path",
    sorted((REPO_ROOT / "paper_results" / "models").rglob("*.pth")),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_public_checkpoints_do_not_embed_private_paths_or_credentials(
    checkpoint_path: Path,
) -> None:
    checkpoint = load_tensor_payload(checkpoint_path, map_location="cpu")
    strings = tuple(_nested_strings(checkpoint))

    assert not any("/home/" in value or "/Users/" in value for value in strings)
    assert not any(
        marker in value.upper()
        for value in strings
        for marker in ("AMPLIFY_TOKEN=", "PASSWORD=", "SECRET_KEY=")
    )
