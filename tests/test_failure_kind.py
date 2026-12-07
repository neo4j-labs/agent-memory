"""How a failed call is classified (`write.failures.failure_kind`, ADR 0235): from the exception
chain, as each LLM class of neo4j-graphrag wraps its provider's error. No provider is called: every
error is a fake shaped like the one a provider SDK raises (`support.provider_errors`)."""

from __future__ import annotations

import pytest

from neo4j_agent_memory.write.failures import FailureKind, failure_kind
from neo4j_agent_memory.write.llm import EmbeddingCallError, ModelCallError
from support.provider_errors import (
    TOO_LONG,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ClientError,
    DeadlineExceeded,
    EndpointConnectionError,
    GenAIServerError,
    ReadTimeout,
    ReadTimeoutError,
    ServiceUnavailable,
    chained,
    openai_style,
    raised,
    rate_limit_exhausted,
)


@pytest.mark.parametrize(("error", "kind"), [
    # The classes that carry an integer status_code (openai, azure-openai, anthropic, mistralai,
    # cohere, ollama), wrapped as neo4j-graphrag wraps them.
    (openai_style(APIStatusError(404, "The model `gpt-4.1-minii` does not exist")), "bad_request"),
    (openai_style(APIStatusError(400, "Invalid prompt: flagged by the content policy")), "bad_request"),
    (openai_style(APIStatusError(401, "Incorrect API key")), "bad_request"),
    (openai_style(APIStatusError(429, "Rate limit reached")), "rate_limit"),
    (openai_style(APIStatusError(408, "Request timeout")), "timeout"),
    (openai_style(APIStatusError(409, "Conflict")), "outage"),
    (openai_style(APIStatusError(500, "Internal error")), "outage"),
    (openai_style(APIStatusError(503, "Service unavailable")), "outage"),
    (openai_style(APIStatusError(529, "Overloaded")), "outage"),  # anthropic's overloaded
    (chained(APIStatusError(503)), "outage"),  # cohere's structured call: the cause, not the context
    (openai_style(APIStatusError(-1, "model runner stopped")), "unknown"),  # ollama with no HTTP status
    # Timeouts and connection errors, by type or by the provider's class name.
    (openai_style(APITimeoutError("Request timed out.")), "timeout"),
    (openai_style(APIConnectionError("Connection error.")), "outage"),
    (raised(ReadTimeout("timed out")), "timeout"),  # mistralai, cohere: httpx's error unwrapped
    (raised(TimeoutError()), "timeout"),
    (raised(ConnectionError("Failed to connect to Ollama")), "outage"),  # ollama's own
    (raised(ConnectionResetError("reset by peer")), "outage"),  # a subclass of Python's ConnectionError
    (chained(ReadTimeoutError("Read timeout on endpoint URL")), "timeout"),  # bedrock
    (chained(EndpointConnectionError("Could not connect to the endpoint URL")), "outage"),  # bedrock
    (raised(DeadlineExceeded("deadline exceeded")), "timeout"),  # vertexai
    # Classes that give no status_code: not transient unless a timeout or a connection error.
    (chained(ClientError("ThrottlingException", 429)), "unknown"),  # bedrock
    (raised(ServiceUnavailable("503 unavailable")), "unknown"),  # vertexai
    (chained(GenAIServerError()), "unknown"),  # gemini
    (chained(ValueError("response blocked by the safety filters")), "unknown"),  # vertexai's blocked reply
    (raised(RuntimeError("scripted failure")), "unknown"),
])
def test_a_call_error_is_classified_from_its_chain(error, kind):
    found = failure_kind(ModelCallError("probe", "m", error))
    assert found == kind and isinstance(found, FailureKind)


async def test_neo4j_graphrags_exhausted_rate_limit_handler_is_a_rate_limit():
    with_status = await rate_limit_exhausted(APIStatusError(429, "Too Many Requests"))
    assert failure_kind(ModelCallError("probe", "m", with_status)) == "rate_limit"
    # A provider with no status_code (VertexAI's "resource exhausted"): neo4j-graphrag's own
    # RateLimitError says it.
    without = await rate_limit_exhausted(RuntimeError("429 Resource exhausted"))
    assert failure_kind(ModelCallError("probe", "m", without)) == "rate_limit"


async def test_a_real_status_decides_over_neo4j_graphrags_text_matched_rate_limit():
    """neo4j-graphrag retries any error whose text holds "429" and raises its RateLimitError with the
    real error below it: a 400 counting 142942 tokens is still a bad request. The mirror case, a real
    429 whose text mentions a 400, is still a rate limit."""
    too_long = await rate_limit_exhausted(APIStatusError(400, TOO_LONG))
    assert type(too_long).__name__ == "RetryError"  # what the handler raised, as run
    assert failure_kind(ModelCallError("probe", "m", too_long)) == "bad_request"
    mirror = openai_style(APIStatusError(429, "Rate limit reached; retrying may give a 400 for this input"))
    assert failure_kind(ModelCallError("probe", "m", mirror)) == "rate_limit"
    assert failure_kind(ModelCallError("probe", "m", await rate_limit_exhausted(mirror.__context__))) == "rate_limit"


def test_a_suppressed_context_is_not_read():
    """An error raised `from None` (openai's client after retrying a 5xx, say) is classified by
    itself, not by the error it replaced."""
    try:
        try:
            raise APIStatusError(503)
        except APIStatusError:
            raise APIStatusError(400, "bad request") from None
    except APIStatusError as error:
        assert failure_kind(ModelCallError("probe", "m", error)) == "bad_request"


def test_the_outermost_status_decides():
    error = openai_style(APIStatusError(400, "bad request"))
    error.__context__.__context__ = APIStatusError(503)  # an older error deeper in the chain
    assert failure_kind(ModelCallError("probe", "m", error)) == "bad_request"


def test_an_embedding_call_error_is_classified_like_a_model_call_error():
    assert failure_kind(EmbeddingCallError("probe", "e", raised(ConnectionError()))) == "outage"
    assert failure_kind(EmbeddingCallError("probe", "e", raised(APIStatusError(429)))) == "rate_limit"
    assert failure_kind(EmbeddingCallError("probe", "e", raised(ValueError("too long")))) == "unknown"
    assert isinstance(EmbeddingCallError("probe", "e", ValueError()), ModelCallError)
    assert str(EmbeddingCallError("probe", "e", ValueError("x"))) == "probe embedding call to e failed: ValueError: x"
    assert str(ModelCallError("probe", "m", ValueError("x"))) == "probe call to m failed: ValueError: x"


@pytest.mark.parametrize(("name", "kind"), [
    ("ConnectionTimeoutError", "timeout"),  # aiohttp's connect timeout
    ("SocketTimeoutError", "timeout"),  # aiohttp's read timeout
    ("ServerTimeoutError", "timeout"),
    ("ClientConnectorError", "outage"),
    ("TimeoutStateError", "unknown"),  # urllib3's misconfigured timeout: left out on purpose
])
def test_a_client_error_is_classified_by_its_class_name(name, kind):
    error = type(name, (Exception,), {})("by name only")  # a fake with the name, and no other base
    assert failure_kind(ModelCallError("probe", "m", raised(error))) == kind
