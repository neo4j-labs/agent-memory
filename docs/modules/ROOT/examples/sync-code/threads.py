"""Call one wrapper from several threads at once."""

from concurrent.futures import ThreadPoolExecutor

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

REQUESTS = [
    ("alice", "flights", "Find us flights to Lisbon on 9 May."),
    ("alice", "museums", "Which museums in Lisbon open on Mondays?"),
    ("bob", "trains", "When is the last train back from Sintra?"),
    ("bob", "tickets", "Can we get Pena Palace tickets for 13 May?"),
]

# tag::threads[]
with SyncMemory(Memory(RelateStore("./threads.rl"))) as memory:
    memory.setup()

    def handle(user, conversation, text):
        """One request of a web server's worker thread, say."""
        memory.remember(Scope(user, conversation_id=conversation), [{"role": "user", "content": text}])
        return memory.short_term.get_conversation(Scope(user, conversation_id=conversation))

    with ThreadPoolExecutor(max_workers=4) as pool:
        conversations = list(pool.map(lambda request: handle(*request), REQUESTS))

    for conversation in conversations:
        print(conversation.user_id, conversation.id, len(conversation.messages), "message")
# end::threads[]
