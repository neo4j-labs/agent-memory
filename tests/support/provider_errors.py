"""Fakes shaped like the errors each LLM class of neo4j-graphrag raises, for the failure policy's
tests (ADR 0235). No provider SDK is installed here, so the shapes are taken from memory of those
SDKs (see `write.failures`); how neo4j-graphrag wraps them, and what its rate-limit handler raises,
is its real code."""

from __future__ import annotations

from typing import Any

from neo4j_graphrag.exceptions import LLMGenerationError
from neo4j_graphrag.utils.rate_limit import RetryRateLimitHandler, async_rate_limit_handler

from write_fakes import FailingLLM


class APIStatusError(Exception):
    """openai's and anthropic's HTTP error (also mistralai's SDKError, cohere's ApiError and
    ollama's ResponseError): an integer `status_code`."""

    def __init__(self, status_code: int, message: str = "error") -> None:
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code


class APIConnectionError(Exception):
    """openai's and anthropic's connection error: no status."""


class APITimeoutError(APIConnectionError):
    """openai's and anthropic's timeout, a subclass of their connection error, not of TimeoutError."""


class ReadTimeout(Exception):
    """httpx's read timeout, which mistralai and cohere let through unwrapped."""


class ReadTimeoutError(Exception):
    """botocore's read timeout, which BedrockLLM wraps."""


class EndpointConnectionError(Exception):
    """botocore's connection error."""


class ClientError(Exception):
    """botocore's error response: the status is inside `response`, not a `status_code`."""

    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"An error occurred ({code})")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}


class ServiceUnavailable(Exception):
    """google.api_core's 503, which VertexAILLM lets through: the status is `code`."""

    code = 503


class DeadlineExceeded(Exception):
    """google.api_core's timeout."""

    code = 504


class GenAIServerError(Exception):
    """google.genai's server error, which GeminiLLM wraps: `code` and `status`, no `status_code`."""

    def __init__(self) -> None:
        super().__init__("503 UNAVAILABLE")
        self.code, self.status = 503, "UNAVAILABLE"


class EmbedderLibraryError(Exception):
    """An embedder's own library failing, with no HTTP status."""


# A 400 whose text holds "429", which neo4j-graphrag's handler takes for a rate limit.
TOO_LONG = ("This model's maximum context length is 128000 tokens. However, your messages resulted in "
            "142942 tokens. Please reduce the length of the messages.")


def openai_style(error: BaseException) -> BaseException:
    """OpenAILLM, AzureOpenAILLM, AnthropicLLM, MistralAILLM, OllamaLLM and CohereLLM's
    invoke: `raise LLMGenerationError(e)` inside the except block, so the provider's error is the
    implicit context, not the cause."""
    try:
        try:
            raise error
        except Exception as e:
            raise LLMGenerationError(e)
    except LLMGenerationError as wrapped:
        return wrapped


def chained(error: BaseException, message: str = "Error calling the model") -> BaseException:
    """BedrockLLM, GeminiLLM, VertexAILLM and CohereLLM's structured call: `raise
    LLMGenerationError(...) from e`, so the provider's error is the cause."""
    try:
        raise LLMGenerationError(message) from error
    except LLMGenerationError as wrapped:
        return wrapped


def raised(error: BaseException) -> BaseException:
    """An error as Python leaves it once raised: with its traceback, and its chain intact."""
    try:
        raise error
    except BaseException as caught:
        return caught


def status(code: int, message: str = "error") -> Any:
    """A `by_marker` error factory: an openai-style HTTP error with this status."""
    return lambda: openai_style(APIStatusError(code, message))


class RateLimitedLLM(FailingLLM):
    """A FailingLLM behind neo4j-graphrag's own rate-limit handler, as its LLM classes are: an error
    whose text it takes for a rate limit is tried twice, with no wait, then raised as its own."""

    _rate_limit_handler = RetryRateLimitHandler(max_attempts=2, min_wait=0, max_wait=0, jitter=False)

    @async_rate_limit_handler
    async def ainvoke(self, input: Any, *, response_format: Any = None, **kwargs: Any) -> Any:
        return await super().ainvoke(input, response_format=response_format, **kwargs)


async def rate_limit_exhausted(provider_error: BaseException) -> BaseException:
    """What neo4j-graphrag's rate-limit handler raises once its retries are used up, run for real."""
    llm = RateLimitedLLM(error=lambda text: openai_style(provider_error))
    try:
        await llm.ainvoke("anything")
    except BaseException as error:  # noqa: BLE001 - the error is what is tested
        return error
    raise AssertionError("the handler did not raise")
