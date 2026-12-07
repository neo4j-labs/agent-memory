"""The chat model from OpenAI: gpt-4.1-mini. Save this file as models.py.

Needs LangChain's OpenAI package (`pip install langchain-openai`) and OPENAI_API_KEY in
the environment.
"""

from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
