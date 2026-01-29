"""Command execution helpers for structural feature tooling."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
import time
from typing import Mapping, Optional, Sequence


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    stderr: str
    returncode: int
    duration: float


class StructFeatureCommandError(RuntimeError):
    """Raised when an external command invocation fails."""

    def __init__(self, *, label: str, result: CommandResult, command: Sequence[str]) -> None:
        self.label = label
        self.result = result
        self.command = list(command)
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        return (
            f"Command '{self.label}' failed with return code {self.result.returncode}"
            f"\nCommand: {' '.join(self.command)}"
            f"\nSTDERR: {self.result.stderr.strip()}"
        )


class StructFeatureCommandRunner:
    """Invoke external tools with consistent output capture."""

    def __init__(
        self, *, env: Optional[Mapping[str, str]] = None, default_timeout: Optional[float] = None
    ) -> None:
        self.env = dict(env) if env else {}
        self.default_timeout = default_timeout

    def run(
        self,
        label: str,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> CommandResult:
        cmd_list = [str(part) for part in command]
        merged_env: Optional[Mapping[str, str]]
        if env is None and not self.env:
            merged_env = None
        else:
            merged_env = dict(self.env)
            if env is not None:
                merged_env.update({str(k): str(v) for k, v in env.items()})

        effective_timeout = timeout if timeout is not None else self.default_timeout
        start = time.monotonic()

        def _coerce_text(value: str | bytes | None) -> str:
            if value is None:
                return ""
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return value

        try:
            proc = subprocess.run(
                cmd_list,
                cwd=cwd,
                env=merged_env,
                capture_output=True,
                text=True,
                check=False,
                timeout=effective_timeout,
            )
            duration = time.monotonic() - start
            result = CommandResult(
                stdout=_coerce_text(proc.stdout),
                stderr=_coerce_text(proc.stderr),
                returncode=proc.returncode,
                duration=duration,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            result = CommandResult(
                stdout=_coerce_text(exc.stdout),
                stderr=_coerce_text(exc.stderr),
                returncode=-1,
                duration=duration,
            )

        if check and result.returncode != 0:
            raise StructFeatureCommandError(label=label, result=result, command=cmd_list)
        return result


__all__ = ["CommandResult", "StructFeatureCommandError", "StructFeatureCommandRunner"]
