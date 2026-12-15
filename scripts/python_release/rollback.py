"""Rollback for files changed during Python release preparation and verification."""

from contextlib import ExitStack
from pathlib import Path


def register_restore(stack: ExitStack, path: Path, original: bytes | None) -> None:
    """Restore the original bytes on unwind, removing files that did not exist."""
    if original is None:
        stack.callback(path.unlink, missing_ok=True)
    else:
        stack.callback(path.write_bytes, original)
