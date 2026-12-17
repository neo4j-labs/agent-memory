"""Call the curation redactor without exposing sensitive input, results or exceptions."""

from collections.abc import Callable

from neo4j_agent_memory.errors import HookError


def call_redactor(hook: Callable[[str], str], value: str, failure: str) -> object:
    """Raise outside the handler so the hook exception cannot survive as context."""
    try:
        return hook(value)
    except Exception:
        pass
    raise HookError(failure, hook="curation.redact")


def redaction_text(value: object) -> str:
    if not isinstance(value, str):
        raise HookError("curation.redact must return text", hook="curation.redact")
    return value


def redact_text(hook: Callable[[str], str], value: str, failure: str) -> str:
    return redaction_text(call_redactor(hook, value, failure))
