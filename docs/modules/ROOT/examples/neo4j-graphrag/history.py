"""A conversation of memory as GraphRAG's message history.

Run trip_planning.py first: it writes ./memory.rl. Save one of the provider files as models.py.
"""

from neo4j_graphrag.generation import GraphRAG

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.graphrag import MemoryContextRetriever, MemoryMessageHistory
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory

from models import llm

QUESTION = "Which of those is vegetarian?"

# tag::history[]
with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    conversation = Scope("alice", conversation_id="restaurants")
    history = MemoryMessageHistory(memory, conversation, window=4)
    rag = GraphRAG(retriever=MemoryContextRetriever(memory, Scope("alice")), llm=llm)

    result = rag.search(query_text=QUESTION, message_history=history)
    print(result.answer)

    # GraphRAG stores nothing: add the new turn yourself.
    history.add_messages([{"role": "user", "content": QUESTION}, {"role": "assistant", "content": result.answer}])
    print(len(history.messages), "messages in the window;",
          len(memory.short_term.get_conversation(conversation).messages), "in the conversation")
# end::history[]
