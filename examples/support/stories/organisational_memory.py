"""The story of `03-organisational-memory.ipynb`: an organisation's memory at four levels, three
agents that each check out their part of it, and the text that proves where each piece went.

The cast: two end users, `alice` and `bob`; three agents, `support` and `research` in the team
`care` and `billing` in the team `finance`, each serving one user; and `pat`, a person who curates.
Each item below keeps its level, its user and its agent, and the strings in `OWN` and `FOREIGN`
are chosen so that their presence or absence in a store can be shown by a plain text search.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Member:
    """An agent of the organisation: its registry name, its team and the one end user it serves
    (the user its token grants)."""

    name: str
    team: str
    user: str


AGENTS = {
    "support": Member("Support agent", "care", "alice"),
    "research": Member("Research agent", "care", "bob"),
    "billing": Member("Billing agent", "finance", "alice"),
}
USERS = ("alice", "bob")
CURATOR = "pat"

# user -> (category, preference): the user level
PREFERENCES = {
    "alice": ("contact", "Alice prefers email, never phone"),
    "bob": ("contact", "Bob prefers a phone call"),
}

# (user, agent) -> messages; the conversation is "<user>-<agent>-1", the team the agent's
CONVERSATIONS = {
    ("alice", "support"): [("user", "My blender arrived with a cracked jug."),
                           ("assistant", "Sorry! A replacement jug ships today.")],
    ("bob", "support"): [("user", "Bob here, my kettle will not switch on."),
                         ("assistant", "Try the reset button under the base.")],
    ("bob", "research"): [("user", "Which kettles have a keep-warm mode?"),
                          ("assistant", "The K200 and the K310 do.")],
    ("alice", "billing"): [("user", "I was charged twice for order 1234."),
                           ("assistant", "Refund of 49 EUR issued.")],
}

# (agent, user served, subject, predicate, object): the agent level, bound to the user served
AGENT_FACTS = [
    ("support", "alice", "Alice", "owns", "Blender B9"),
    ("support", "bob", "Bob", "owns", "Kettle K100"),
    ("research", "bob", "K310", "has_feature", "keep-warm mode"),
    ("billing", "alice", "Order 1234", "was_refunded", "49 EUR"),
]
# (agent, user served, subject, predicate, object): the team level, the agent's team
TEAM_FACTS = [
    ("support", "alice", "Care team", "escalates_to", "Dana after 2 failed fixes"),
    ("billing", "alice", "Finance team", "refund_limit_is", "200 EUR without approval"),
]
# The workspace level, written by the administrator
WORKSPACE_ENTITY = ("Blender B9", "product", "Our best-selling blender")
WORKSPACE_FACT = ("Returns", "window_is", "30 days")

# Text each local store must hold after check-out, and text it must not hold (another user's,
# another agent's, another team's). Matched as substrings, ignoring case.
OWN = {
    "support": ["cracked jug", "Alice prefers", "Alice owns", "Dana after", "30 days", "Blender B9"],
    "research": ["keep-warm", "Bob prefers", "K310", "Dana after", "30 days"],
    "billing": ["charged twice", "Alice prefers", "was refunded", "200 EUR", "30 days"],
}
FOREIGN = {
    "support": ["bob", "kettle", "K100", "K310", "keep-warm", "phone call", "charged twice", "was refunded",
                "200 EUR", "refund limit"],
    "research": ["alice", "cracked jug", "charged twice", "was refunded", "200 EUR", "K100", "switch on",
                 "reset button"],
    "billing": ["bob", "kettle", "K310", "keep-warm", "cracked jug", "Alice owns", "Dana after", "escalates"],
}
# What a session on the central store with support's grants must not return
CENTRAL_FOREIGN = ["bob", "kettle", "K100", "K310", "keep-warm", "charged twice", "was refunded", "200 EUR",
                   "refund limit"]
CENTRAL_QUESTION = "kettle refund K310 charged twice"
# A search aimed at bob's fact in support's memory, which support's grants must not reach
FOREIGN_PROBE = "Bob owns Kettle K100"
WIDE_QUESTION = "kettle refund jug"


@dataclass(frozen=True)
class Offline:
    """What an agent does while it works from its own store alone."""

    conversation: str        # the checked-out conversation the follow-up goes into
    question: str            # the question its context is assembled for
    follow_up: str           # one user message appended to `conversation`
    run_conversation: str    # a new conversation, recorded as a run
    task: str
    run: tuple               # ((role, content), ...)
    success: bool
    outcome: str
    fact: tuple              # (subject, predicate, object), the agent level


OFFLINE = {
    "support": Offline("alice-support-1",
                       "The new jug fits, but the Blender B9 lid seal leaks. What do we know about this customer?",
                       "The new jug fits, thanks. The lid seal still leaks.",
                       "alice-support-2", "Fix the leaking lid seal",
                       (("user", "The lid seal leaks."), ("assistant", "Replace seal S-12; it ships free.")),
                       True, "Replacement seal S-12 sent", ("Blender B9", "lid_seal_part_is", "S-12")),
    "research": Offline("bob-research-1", "Which kettles keep warm?",
                        "Does the K310 come in black?",
                        "bob-research-2", "List the Blender B9 spare parts",
                        (("user", "Which spare parts does the Blender B9 take?"),
                         ("assistant", "From the parts catalogue: lid seal part S-12 and jug J-4.")),
                        True, "Found both parts in the catalogue", ("Blender B9", "lid_seal_part_is", "S-12")),
    "billing": Offline("alice-billing-1", "Was the refund for order 1234 issued?",
                       "Thanks, refund received.",
                       "alice-billing-2", "Explain an invoice line",
                       (("user", "What is fee F-3?"), ("assistant", "A delivery surcharge.")),
                       False, "Not resolved: the customer still disputes fee F-3",
                       ("Fee F-3", "means", "delivery surcharge")),
}
# The entity support contributes while serving alice: product text only, nothing personal
CONTRIBUTED_ENTITY = ("Seal S-12", "product", "Replacement lid seal for the Blender B9")

# Writes support's own library refuses
REFUSED_TEAM_FACT = ("Care team", "uses", "Zendesk")
REFUSED_WORKSPACE_FACT = ("Returns", "window_is", "90 days")
REFUSED_MESSAGE = "Planted by support"

# Research's write while its own agent space is read-only
LATE_FACT = ("K200", "price_is", "59 EUR")

# The lesson a person curates: a substring of "Blender B9 lid seal part is S-12"
SEAL = "lid seal"

# Erasure: billing's offline message, and text only alice's memory holds. Every string searched for
# has a character a hexadecimal identifier cannot hold, so no node's id can match it by chance.
CARD_MESSAGE = "My card ends in 4242, keep it on file."
ALICE_ONLY = ["cracked jug", "charged twice", "lid seal still leaks", "refund received", "ends in 4242",
              "Alice prefers", "Alice owns", "disputes fee"]

# Graph Data Science: product entities a program writes for research, and their links
PRODUCTS = {"Kettle K310": "product", "Kettle K200": "product", "Kettle K100": "product",
            "Keep-warm mode": "feature", "Acme Kettles": "organization"}
PRODUCT_LINKS = [("Acme Kettles", "MAKES", "Kettle K310"), ("Acme Kettles", "MAKES", "Kettle K200"),
                 ("Acme Kettles", "MAKES", "Kettle K100"), ("Kettle K310", "HAS_FEATURE", "Keep-warm mode"),
                 ("Kettle K310", "REPLACES", "Kettle K100")]
