"""Rollback for files changed during Python release preparation and verification."""

from contextlib import ExitStack, suppress
from pathlib import Path


def _remove_empty(directory: Path) -> None:
    # A check may have left other files here. Keep them and the original failure.
    with suppress(OSError):
        directory.rmdir()


def create_parents(stack: ExitStack, path: Path) -> None:
    """Register only the directories we create, before registering file restoration."""
    for parent in reversed(path.parents):
        if not parent.exists():
            parent.mkdir()
            stack.callback(_remove_empty, parent)


def register_restore(stack: ExitStack, path: Path, original: bytes | None) -> None:
    """Restore the original bytes on unwind, removing files that did not exist."""
    if original is None:
        stack.callback(path.unlink, missing_ok=True)
    else:
        stack.callback(path.write_bytes, original)
