"""Host-local workspace discovery and its fixed ripgrep processes."""

from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import IO, Any

from vv_agent.workspace.base import WorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend


@cache
def _resolve_rg_executable() -> str | None:
    script_names = ("rg.exe", "rg.cmd", "rg") if os.name == "nt" else ("rg",)
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        for script_name in script_names:
            candidate = Path(scripts_dir) / script_name
            if candidate.exists():
                return str(candidate)
    return shutil.which("rg")


@dataclass(slots=True)
class RipgrepOutput[T: (str, bytes)]:
    stdout: IO[T]
    returncode: int | None = None
    stop: bool = False


@dataclass(frozen=True, slots=True)
class LocalEnvironment:
    files: LocalWorkspaceBackend
    allow_outside: bool = False

    @classmethod
    def for_workspace(cls, files: WorkspaceBackend, *, allow_outside: bool = False) -> LocalEnvironment | None:
        # Backend subclasses may add an ACL that a native process would bypass.
        if type(files) is LocalWorkspaceBackend:
            return cls(files, allow_outside and files.allow_outside_root)
        return None

    def resolve_path(self, path: str) -> Path:
        target = self.files._resolve(path)
        if not self.allow_outside and not target.is_relative_to(self.files.root):
            raise ValueError(f"Path escapes workspace: {path}")
        return target

    def output_path(self, candidate: Path) -> str | None:
        resolved = candidate.resolve()
        if resolved.is_relative_to(self.files.root):
            return resolved.relative_to(self.files.root).as_posix()
        return str(resolved) if self.allow_outside else None

    def find_files(
        self, directory: Path, *, glob_patterns: Sequence[str], include_hidden: bool
    ) -> AbstractContextManager[RipgrepOutput[bytes] | None]:
        arguments = ["--files", "--null", "--no-messages", "--no-ignore", "--no-ignore-vcs"]
        if include_hidden:
            arguments.append("--hidden")
        for pattern in glob_patterns:
            arguments.extend(["--glob", pattern])
        return self._ripgrep([*arguments, "."], directory, text=False)

    def search_files(
        self,
        directory: Path,
        *,
        pattern: str,
        glob_patterns: Sequence[str],
        type_globs: Sequence[str],
        case_insensitive: bool,
        multiline: bool,
        context_before: int,
        context_after: int,
        include_hidden: bool,
        include_ignored: bool,
        literal: bool,
    ) -> AbstractContextManager[RipgrepOutput[str] | None]:
        arguments = ["--json", "--line-number", "--color", "never", "--no-messages"]
        if include_hidden:
            arguments.append("--hidden")
        if include_ignored:
            arguments.extend(["--no-ignore", "--no-ignore-vcs"])
        if case_insensitive:
            arguments.append("-i")
        if multiline:
            arguments.extend(["--multiline", "--multiline-dotall"])
        if literal:
            arguments.append("--fixed-strings")
        if context_before > 0:
            arguments.extend(["--before-context", str(context_before)])
        if context_after > 0:
            arguments.extend(["--after-context", str(context_after)])
        for glob_pattern in glob_patterns:
            arguments.extend(["--glob", glob_pattern])
        for type_glob in type_globs:
            arguments.extend(["--iglob", type_glob])
        return self._ripgrep([*arguments, "--regexp", pattern, "."], directory, text=True)

    @contextmanager
    def _ripgrep(self, arguments: list[str], directory: Path, *, text: bool) -> Iterator[RipgrepOutput[Any] | None]:
        cwd = self.resolve_path(str(directory))
        executable = _resolve_rg_executable()
        if executable is None:
            yield None
            return
        try:
            process = subprocess.Popen(
                [executable, "--no-config", *arguments],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8" if text else None,
                errors="replace" if text else None,
            )
        except OSError:
            yield None
            return
        assert process.stdout is not None
        output = RipgrepOutput(process.stdout)
        try:
            yield output
            if output.stop:
                process.terminate()
        except BaseException:
            process.kill()
            raise
        finally:
            try:
                output.returncode = process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                output.returncode = process.wait(timeout=1)
            finally:
                output.stdout.close()
