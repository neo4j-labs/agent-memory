"""Validate a recorded decision and simulate a resumable session import."""

from neo4j_agent_memory.memory.distillation_models import DecisionStatement

SESSION = "trip-7"
MESSAGES = [
    ("trip-7", "m1", "I chose the train over flying to save money."),
    ("trip-8", "m2", "I chose a bus."),
]


def main() -> None:
    completed: set[str] = set()
    sources: dict[str, DecisionStatement] = {}
    selected = [(key, text) for session, key, text in MESSAGES if session == SESSION]
    for key, text in selected:
        if key in completed:
            continue
        decision = DecisionStatement(
            statement=text,
            chosen="train",
            alternatives=["flying"],
            reason="save money",
            status="decided",
            date=None,
        )
        sources[key] = decision
        completed.add(key)
    pending = [key for key, _ in selected if key not in completed]
    assert sources["m1"].chosen == "train"
    assert "m2" not in sources
    print(f"Source m1: {sources['m1'].statement}")
    print(
        f"Session {SESSION}: {len(sources)} decision, {len(completed)} source, "
        f"{len(pending)} messages left"
    )


if __name__ == "__main__":
    main()
