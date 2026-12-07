"""One conversation of memory as a LangChain chat history: read it, add a turn, read it again."""

from langchain_core.messages import HumanMessage, SystemMessage
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory_langchain import MemoryChatMessageHistory

from models import model

# tag::open[]
with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    memory.setup()
    # end::open[]
    # tag::turns[]
    history = MemoryChatMessageHistory(memory, Scope("alice", conversation_id="trip-planning"))
    for question in ("I'm planning a trip to Lisbon in May with my partner Bob.", "Our budget is $6,200."):
        prompt = [SystemMessage("You help Alice plan her trips."), *history.messages, HumanMessage(question)]
        reply = model.invoke(prompt)
        history.add_messages([HumanMessage(question), reply])
    # end::turns[]

    # tag::read[]
    for message in history.messages:
        print(f"{message.type}: {message.content}")
    last_two = MemoryChatMessageHistory(memory, Scope("alice", conversation_id="trip-planning"), window=2)
    print("window=2:", [message.content for message in last_two.messages])
    # end::read[]
