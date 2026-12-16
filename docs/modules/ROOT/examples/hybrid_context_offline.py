"""Inspect a hybrid retrieval configuration and a recorded result."""

from neo4j_agent_memory.memory.context_types import AssembledContext, RetrievalOptions

SESSION = "trip-7"


def main() -> None:
    options = RetrievalOptions(
        token_budget=800,
        include_outline=True,
        outline_detail="stretch",
        outline_share=0.25,
        keyword=True,
        chunk_entities=2,
        preference_search=3,
    )
    assert options.outline_share is not None
    allowance = int(options.token_budget * options.outline_share)
    result = AssembledContext(
        text="The traveller prefers trains. The booking reference is AB42.",
        details={"fixture_sources": ["m1", "m4"]},
    )
    print(f"Session {SESSION}: {options.token_budget} tokens, {allowance} outline tokens")
    print(result.text)
    print("Recorded sources:", ", ".join(result.details["fixture_sources"]))
    assert options.keyword and options.chunk_entities == 2
    assert options.preference_search == 3


if __name__ == "__main__":
    main()
