"""The memory tools as LangChain tools: bind them to a chat model and run the calls it asks for."""

from langchain_core.messages import HumanMessage
from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.sync import SyncMemory
from neo4j_agent_memory_langchain import memory_tools

from models import model

with SyncMemory(Memory(RelateStore("./memory.rl"))) as memory:
    # tag::tools[]
    tools = memory_tools(memory, Scope("alice", conversation_id="lisbon-restaurants"))
    print([tool.name for tool in tools])
    by_name = {tool.name: tool for tool in tools}
    model_with_tools = model.bind_tools(tools)
    # end::tools[]

    # tag::loop[]
    for question in ("Remember that Bob is vegetarian.", "Look up Bob's diet."):
        messages = [HumanMessage(question)]
        reply = model_with_tools.invoke(messages)
        while reply.tool_calls:
            messages.append(reply)
            for call in reply.tool_calls:
                result = by_name[call["name"]].invoke(call)  # a ToolMessage holding the result as JSON
                print("call:  ", call["name"], call["args"])
                print("return:", result.content)
                messages.append(result)
            reply = model_with_tools.invoke(messages)
        print("output:", reply.content)
    # end::loop[]
