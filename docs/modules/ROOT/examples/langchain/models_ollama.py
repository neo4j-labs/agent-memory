"""The chat model run locally by Ollama: llama3.2. Save this file as models.py.

Needs LangChain's Ollama package (`pip install langchain-ollama`), and Ollama running on
this machine with the model pulled (`ollama pull llama3.2`).
"""

from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2", temperature=0)
