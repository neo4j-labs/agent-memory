"""Resolve references in a recorded conversation thread offline."""

from neo4j_agent_memory.memory.communities import parse_thread, positions_in

MESSAGES = ["Choose a train", "Check the weather", "Book the morning departure"]
THREAD = """# Travel plans
- Chose rail travel (#1)
- Selected the morning departure (#3)
"""


def main() -> None:
    title, bullets = parse_thread(THREAD)
    indexes = positions_in(bullets)
    assert indexes == [0, 2]
    print(f"Thread: {title}")
    for index in indexes:
        print(f"#{index + 1}: {MESSAGES[index]}")
    print(f"Referenced messages: {len(indexes)}")


if __name__ == "__main__":
    main()
