"""Measure synthetic model usage without making a provider request."""

from neo4j_agent_memory.llm.usage import record, since, snapshot

MODEL = "gpt-5-mini"


def main() -> None:
    before = snapshot()
    record(MODEL, input_tokens=100, cached_tokens=20, output_tokens=30, reasoning_tokens=10)
    record(MODEL, input_tokens=50, output_tokens=15, reasoning_tokens=5)
    delta = since(before)[MODEL]
    assert delta["requests"] == 2
    assert delta["cached_tokens"] == 20
    assert delta["reasoning_tokens"] == 15
    print(
        f"Requests: {delta['requests']}, input: {delta['input_tokens']}, "
        f"output: {delta['output_tokens']}, reasoning: {delta['reasoning_tokens']}"
    )
    print(f"Cached input: {delta['cached_tokens']}")
    after = snapshot()
    assert since(after) == {}
    print("Additional usage: none")


if __name__ == "__main__":
    main()
