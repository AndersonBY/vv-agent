from __future__ import annotations

import codecs
import errno
import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from vv_agent.kernel._tool_values import ToolArtifactRef
from vv_agent.workspace.base import WorkspaceBackend


def read_chunks(backend: WorkspaceBackend, path: str) -> Iterable[bytes]:
    reader = getattr(backend, "_read_bytes_chunks", None)
    if reader is not None and "_read_bytes_chunks" in type(backend).__dict__:
        return reader(path)
    # Custom backends retain their existing read contract.
    return (backend.read_bytes(path),)


@dataclass(frozen=True, slots=True)
class TextScan:
    size_bytes: int
    sha256: str
    valid_utf8: bool


def scan_text(
    backend: WorkspaceBackend, path: str, consume: Callable[[str], None], *, expected: ToolArtifactRef | None = None
) -> TextScan:
    """Hash and decode the same byte stream; publish only after full validation."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    size = 0
    valid = True
    for chunk in read_chunks(backend, path):
        size += len(chunk)
        if expected is not None and size > expected.size_bytes:
            raise OSError(errno.EIO, "retained tool artifact differs from the committed result")
        digest.update(chunk)
        if valid:
            try:
                text = decoder.decode(chunk)
            except UnicodeDecodeError:
                valid = False
            else:
                consume(text)
    if valid:
        try:
            consume(decoder.decode(b"", final=True))
        except UnicodeDecodeError:
            valid = False
    checksum = digest.hexdigest()
    if expected is not None and (not valid or size != expected.size_bytes or checksum != expected.sha256):
        raise OSError(errno.EIO, "retained tool artifact differs from the committed result")
    return TextScan(size, checksum, valid)
