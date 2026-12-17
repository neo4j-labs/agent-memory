"""The story of `02-one-agent-neo4j-gds.ipynb`: the story of `01-one-agent-relate.ipynb` (Dana,
Northwind Labs, the Acme Cloud support agent) continued on Neo4j with a bigger world. In four more
support tickets Dana describes four parts of Northwind Labs (ingestion, billing, analytics and
identity), each message naming two things and the verb between them, so that extraction writes a
graph with clusters and bridges for the graph algorithms to find.

- `FACTS`: the bigger world, one row per message: source, relation type, target, the message's text
  and the pattern that finds the verb (the last two only teach the stand-in).
- `WORLD`: the four tickets made of those messages, `ticket-201` to `ticket-204`.
- `PLAN_CHANGE`: a later ticket that changes the plan again and names a variant of a person's name.
- `QUESTION`: the graph question the context cells ask.
- `KEY_RUNS`: three runs of a new task, rotating signing keys, with three tools not used before.
- `BROWSER_QUERIES`: three queries to paste into Neo4j Browser, each a (title, Cypher) pair.
- `ENTITIES`, `RELATIONS`, `SLOTS`: what the stand-in model is taught, notebook 01's teaching and
  this world's (the notebook's models cell uses them only when no model key is set).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from support.stories import one_agent_relate as base
from support.stories.one_agent_relate import Run, RunStep, Ticket, day

USER = base.USER

# The bigger world's new names: (type, description).
WORLD_ENTITIES: dict[str, tuple[str, str | None]] = {
    # ingestion
    "Kafka": ("object", "Northwind Labs' event bus"),
    "Data Platform team": ("organization", "The team that runs ingestion at Northwind Labs"),
    "Sam Patel": ("person", "On-call DBA in the Data Platform team"),
    "schema registry": ("object", None),
    # billing
    "billing service": ("object", "Northwind Labs' billing backend"),
    "Acme Redis": ("object", "Acme Cloud's managed Redis"),
    "Stripe": ("organization", "A payment provider"),
    "us-east": ("location", "An Acme Cloud region"),
    "Priya Shah": ("person", "Payments engineer"),
    "Payments team": ("organization", None),
    "invoice job": ("object", "The monthly invoice run"),
    # analytics
    "analytics warehouse": ("object", "Northwind Labs' data warehouse"),
    "Acme Warehouse": ("object", "Acme Cloud's managed warehouse"),
    "dbt": ("object", "A transformation tool"),
    "Looker": ("object", "A BI tool"),
    "Lena Vogel": ("person", "Analytics lead"),
    "BI team": ("organization", None),
    "nightly batch": ("event", "The 02:00 UTC load"),
    # identity
    "auth service": ("object", "Northwind Labs' login service"),
    "Keycloak": ("object", "An identity provider"),
    "Acme KMS": ("object", "Acme Cloud's key management"),
    "Tom Becker": ("person", "Security engineer"),
    "Security team": ("organization", None),
    "SSO rollout": ("event", "The single sign-on rollout"),
}

# (source, relation type, target, the message's text, the pattern that finds the verb in it)
FACTS: list[tuple[str, str, str, str, str]] = [
    # ticket-201: ingestion
    ("Sam Patel", "MEMBER_OF", "Data Platform team", "Sam Patel is a member of the Data Platform team.", r"\bmember of\b"),
    ("Data Platform team", "OWNS", "ingestion service", "The Data Platform team owns the ingestion service.", r"\bowns\b"),
    ("ingestion service", "READS_FROM", "Kafka", "The ingestion service reads from Kafka.", r"\breads from\b"),
    ("Kafka", "USES", "schema registry", "Kafka uses the schema registry for every topic.", r"\buses\b"),
    ("Kafka", "RUNS_IN", "eu-central", "Kafka runs in eu-central next to the database.", r"\bruns in\b"),
    ("Data Platform team", "OWNS", "Kafka", "The Data Platform team owns Kafka too.", r"\bowns\b"),
    ("Sam Patel", "KNOWS", "Dana", "Sam Patel knows Dana well, they started together.", r"\bknows\b"),
    # ticket-202: billing
    ("Priya Shah", "MEMBER_OF", "Payments team", "Priya Shah is a member of the Payments team.", r"\bmember of\b"),
    ("Payments team", "OWNS", "billing service", "The Payments team owns the billing service.", r"\bowns\b"),
    ("billing service", "USES", "Acme Redis", "The billing service uses Acme Redis as a cache.", r"\buses\b"),
    ("billing service", "USES", "Stripe", "The billing service uses Stripe for card payments.", r"\buses\b"),
    ("Acme Redis", "RUNS_IN", "us-east", "Acme Redis runs in us-east for the billing team.", r"\bruns in\b"),
    ("invoice job", "PART_OF", "billing service", "The invoice job is part of the billing service.", r"\bpart of\b"),
    ("billing service", "READS_FROM", "Acme Postgres",
     "The billing service reads from Acme Postgres for customer records.", r"\breads from\b"),
    ("Payments team", "OWNS", "invoice job", "The Payments team owns the invoice job.", r"\bowns\b"),
    # ticket-203: analytics
    ("Lena Vogel", "MEMBER_OF", "BI team", "Lena Vogel is a member of the BI team.", r"\bmember of\b"),
    ("BI team", "OWNS", "analytics warehouse", "The BI team owns the analytics warehouse.", r"\bowns\b"),
    ("analytics warehouse", "RUNS_ON", "Acme Warehouse", "The analytics warehouse runs on Acme Warehouse.", r"\bruns on\b"),
    ("dbt", "WRITES_TO", "analytics warehouse", "dbt writes to the analytics warehouse every night.", r"\bwrites to\b"),
    ("Looker", "READS_FROM", "analytics warehouse", "Looker reads from the analytics warehouse.", r"\breads from\b"),
    ("nightly batch", "LOADS", "analytics warehouse", "The nightly batch loads the analytics warehouse.", r"\bloads\b"),
    ("nightly batch", "READS_FROM", "Kafka", "The nightly batch reads from Kafka at 02:00.", r"\breads from\b"),
    ("BI team", "OWNS", "dbt", "The BI team owns dbt and the models.", r"\bowns\b"),
    ("Lena Vogel", "KNOWS", "Sam Patel", "Lena Vogel knows Sam Patel from the nightly batch incidents.", r"\bknows\b"),
    # ticket-204: identity, and each team's place in the company
    ("Tom Becker", "MEMBER_OF", "Security team", "Tom Becker is a member of the Security team.", r"\bmember of\b"),
    ("Security team", "OWNS", "auth service", "The Security team owns the auth service.", r"\bowns\b"),
    ("auth service", "USES", "Keycloak", "The auth service uses Keycloak.", r"\buses\b"),
    ("Keycloak", "USES", "Acme KMS", "Keycloak uses Acme KMS for signing keys.", r"\buses\b"),
    ("Acme KMS", "RUNS_IN", "us-east", "Acme KMS runs in us-east.", r"\bruns in\b"),
    ("Security team", "OWNS", "SSO rollout", "The Security team owns the SSO rollout.", r"\bowns\b"),
    ("Looker", "PARTICIPATED_IN", "SSO rollout", "Looker participated in the SSO rollout.", r"\bparticipated in\b"),
    ("Tom Becker", "KNOWS", "Priya Shah", "Tom Becker knows Priya Shah from the PCI audit.", r"\bknows\b"),
    ("Data Platform team", "MEMBER_OF", "Northwind Labs", "The Data Platform team is a member of Northwind Labs.",
     r"\bmember of\b"),
    ("Payments team", "MEMBER_OF", "Northwind Labs", "The Payments team is a member of Northwind Labs.", r"\bmember of\b"),
    ("BI team", "MEMBER_OF", "Northwind Labs", "The BI team is a member of Northwind Labs.", r"\bmember of\b"),
    ("Security team", "MEMBER_OF", "Northwind Labs", "The Security team is a member of Northwind Labs.", r"\bmember of\b"),
]


def _ticket(conversation_id: str, start: datetime, sentences: list[str]) -> Ticket:
    return Ticket(conversation_id, start, tuple(
        {"role": "user", "content": text, "created_at": start + timedelta(minutes=2 * i)}
        for i, text in enumerate(sentences)))


WORLD: tuple[Ticket, ...] = (
    _ticket("ticket-201", day(25), [fact[3] for fact in FACTS[0:7]]),    # ingestion
    _ticket("ticket-202", day(26), [fact[3] for fact in FACTS[7:15]]),   # billing
    _ticket("ticket-203", day(27), [fact[3] for fact in FACTS[15:24]]),  # analytics
    _ticket("ticket-204", day(28), [fact[3] for fact in FACTS[24:]]),    # identity, and the teams
)

# The plan changes again, and Tom Becker is named as Thomas Becker.
PLAN_CHANGE = _ticket("ticket-240", day(30), [
    "Quick update: Northwind Labs moved from the Premium plan to the Enterprise plan yesterday.",
    "Thomas Becker is a member of the Security team and will own the key rotation.",
])

QUESTION = "The nightly batch failed again and Looker shows stale data. Who owns this and what does it depend on?"


def _rotation(conversation_id: str, customer: str, key: str, at: datetime) -> Run:
    return Run(conversation_id, f"Rotate the signing keys in Acme KMS for {customer}", (
        RunStep("Find the customer's key ring", "list the keys", "kms_list_keys", {"customer": customer.lower()},
                [f"{key}-1", f"{key}-2"], "success"),
        RunStep("Rotate the primary key", "rotate the key", "kms_rotate", {"key": f"{key}-1"},
                {"new_key": f"{key}-3"}, "success"),
        RunStep("Tell the identity provider", "update Keycloak", "keycloak_update_keys", {"key": f"{key}-3"},
                {"updated": True}, "success"),
    ), "Keys rotated; Keycloak signs with the new key", True, at)


KEY_RUNS: tuple[Run, ...] = (
    _rotation("ticket-250", "Northwind Labs", "nw", day(32, 10)),
    _rotation("ticket-251", "Contoso", "co", day(33, 10)),
    _rotation("ticket-252", "Fabrikam", "fb", day(34, 10)),
)

BROWSER_QUERIES: tuple[tuple[str, str], ...] = (
    ("The entity graph, coloured by community", """\
MATCH (e:Entity {userId: 'dana'})-[r]->(f:Entity {userId: 'dana'})
WHERE e.mergedInto IS NULL AND f.mergedInto IS NULL
OPTIONAL MATCH (e)-[ic:IN_COMMUNITY]->(c:Community)
OPTIONAL MATCH (f)-[fc:IN_COMMUNITY]->(d:Community)
RETURN e, r, f, ic, c, fc, d"""),
    ("A fact that changed, the messages it came from and what it is about", """\
MATCH (old:Statement)-[s:SUPERSEDED_BY]->(new:Statement)
OPTIONAL MATCH (old)-[e1:EXTRACTED_FROM]->(m1:Message)
OPTIONAL MATCH (new)-[e2:EXTRACTED_FROM]->(m2:Message)
OPTIONAL MATCH (new)-[a:ABOUT]->(x:Entity)
RETURN old, s, new, e1, m1, e2, m2, a, x"""),
    ("A support run: trace, steps, tool calls and the decision", """\
MATCH (c:Conversation {id: 'ticket-117'})-[h:HAS_TRACE]->(t:ReasoningTrace)-[hs:HAS_STEP]->(s:AgentStep)
OPTIONAL MATCH (s)-[u:USED_TOOL]->(tc:ToolCall)-[i:INSTANCE_OF]->(tool:Tool)
OPTIONAL MATCH (d:Statement:Decision {traceId: t.id})-[ab:ABOUT]->(x:Entity)
RETURN c, h, t, hs, s, u, tc, i, tool, d, ab, x"""),
)

# What the stand-in is taught: notebook 01's names, relations and slot, and this world's. A real model
# reads the messages itself and is given none of this.
ENTITIES: dict[str, tuple[str, str | None]] = {
    **base.ENTITIES, **WORLD_ENTITIES, "Thomas Becker": ("person", "Security engineer")}
RELATIONS: list[tuple[str, str, str, str]] = [
    *base.RELATIONS,
    *[(source, verb, target, kind) for source, kind, target, _, verb in FACTS],
    ("Thomas Becker", r"\bmember of\b", "Security team", "MEMBER_OF"),
]
SLOTS: list[tuple[str, str, str]] = base.SLOTS
