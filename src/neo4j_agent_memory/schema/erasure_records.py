"""Keys for the durable whole-partition erasure record."""

ERASURE_PREFIX = "forget:"
PUBLICATION_PREFIX = "publishing:"


def erasure_id(user: str) -> str:
    return ERASURE_PREFIX + user
