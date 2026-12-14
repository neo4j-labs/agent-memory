"""The model-call cache a notebook's models cell uses."""

from __future__ import annotations

import os
from pathlib import Path

from neo4j_agent_memory.model_calls import FileCache, MemoryCache, ModelCaller


def cache_directory() -> Path:
    """The folder of the model-call cache: `NAM_EXAMPLES_CACHE` when it is set, otherwise
    `examples/.cache` (git-ignored)."""
    named = os.environ.get("NAM_EXAMPLES_CACHE", "").strip()
    return Path(named) if named else Path(__file__).resolve().parents[1] / ".cache"


def model_caller(*, persistent: bool = True) -> ModelCaller:
    """A `ModelCaller` for `Memory(..., calls=...)`: every model call goes through it, so its
    ledger counts what the notebook used. With `persistent`, replies are kept on disk in
    `cache_directory()`, so running an unchanged cell again makes no new call to the provider.
    Without it (the stand-ins, which cost nothing) the cache lives only as long as the kernel,
    so a changed models cell never meets a reply cached for the old one."""
    if not persistent:
        return ModelCaller(cache=MemoryCache())
    directory = cache_directory()
    directory.mkdir(parents=True, exist_ok=True)
    return ModelCaller(cache=FileCache(directory))
