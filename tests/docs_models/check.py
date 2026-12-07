"""Check one provider file of a model-backed example, in a fresh interpreter:

    python tests/docs_models/check.py PROVIDER.py STAND_IN_MODULE

It runs the provider file (say `models_openai.py`) against the installed neo4j-graphrag
and neo4j-agent-memory, with the model clients' own packages (`openai`, `ollama`) replaced
by stubs that accept anything, so no key, server or network is needed and nothing is
contacted. Then it prints, as JSON, what each name the file defines is, and what the same
name is in the stand-in module (`docs_models.<STAND_IN_MODULE>`).

What this checks: the file's imports exist in the installed packages; each class is
constructed with the arguments the file gives, so neo4j-graphrag's own parameters (a
required `model`, a misspelt keyword that it does not pass on) are checked; and what kind
of thing each name is (an embedder, an LLM and whether it supports structured output, or
another value and its type). What it cannot check: the arguments neo4j-graphrag passes on
to the client package (`base_url`, `host`, `api_key`), the model names, that a server or
key exists, and the vectors' length or the replies a real model gives.

The framework adapters' examples (a group with `requires`) choose a framework's model
instead, and are checked here in the adapter's environment:

- Pydantic AI: a model given as a `"provider:model"` string is described as a Pydantic AI
  model when the installed Pydantic AI knows the provider's name; its client package (such
  as `openai`) need not be installed, and the model name is not checked. A `Model` object
  (the stand-ins' `FunctionModel`) is one too.
- LangChain: the provider packages `langchain_openai` and `langchain_ollama` are stubbed,
  with only the chat model classes named in STUBBED_CHAT_MODELS, so a misspelt class name
  fails to import but no keyword argument is checked; an instance of one, or of LangChain's
  `BaseChatModel` (the stand-ins' fake chat model), is described as a LangChain chat model.
"""

from __future__ import annotations

import ast
import importlib
import json
import runpy
import sys
import types
from pathlib import Path
from typing import Any

STUBBED = ("openai", "ollama")
# LangChain's provider packages, which no test environment installs: the chat model classes the stubs have.
STUBBED_CHAT_MODELS = {"langchain_openai": ("ChatOpenAI",), "langchain_ollama": ("ChatOllama",)}


class _Anything:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        return _Anything()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _Anything()


class _StubbedChatModel(_Anything):
    """An instance of a stubbed LangChain chat model class."""


def stub_clients() -> None:
    for name in STUBBED:
        module = types.ModuleType(name)
        module.__getattr__ = lambda attr: _Anything  # type: ignore[method-assign]
        sys.modules[name] = module
    for name, classes in STUBBED_CHAT_MODELS.items():
        module = types.ModuleType(name)
        for cls in classes:
            setattr(module, cls, type(cls, (_StubbedChatModel,), {"__module__": name}))
        sys.modules[name] = module


def is_pydantic_ai_model(value: Any) -> bool:
    """A Pydantic AI `Model`, or a "provider:model" string whose provider Pydantic AI knows."""
    try:
        from pydantic_ai.models import Model, parse_model_id
        from pydantic_ai.providers import infer_provider_class
    except ImportError:
        return False
    if isinstance(value, Model):
        return True
    if not isinstance(value, str) or parse_model_id(value)[0] is None:
        return False
    try:
        infer_provider_class(parse_model_id(value)[0])
    except ValueError:  # a provider name Pydantic AI does not know
        return False
    except ImportError:  # a known provider whose client package is not installed here
        pass
    return True


def is_langchain_chat_model(value: Any) -> bool:
    if isinstance(value, _StubbedChatModel):
        return True
    try:
        from langchain_core.language_models import BaseChatModel
    except ImportError:
        return False
    return isinstance(value, BaseChatModel)


def defined_names(path: Path) -> list[str]:
    """The public names a file assigns at top level (imports are not counted)."""
    names: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            for leaf in ast.walk(target):
                if isinstance(leaf, ast.Name) and not leaf.id.startswith("_") and leaf.id not in names:
                    names.append(leaf.id)
    return names


def describe(value: Any) -> dict[str, Any]:
    from neo4j_graphrag.embeddings.base import Embedder
    from neo4j_graphrag.llm.base import LLMInterface, LLMInterfaceV2

    if isinstance(value, Embedder):
        return {"kind": "embedder"}
    if isinstance(value, (LLMInterface, LLMInterfaceV2)):
        return {"kind": "llm", "structured_output": getattr(value, "supports_structured_output", False) is True}
    if is_pydantic_ai_model(value):
        return {"kind": "pydantic-ai model"}
    if is_langchain_chat_model(value):
        return {"kind": "langchain chat model"}
    return {"kind": "value", "type": type(value).__name__}


def main(argv: list[str]) -> int:
    provider, stand_in = Path(argv[1]), argv[2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/, for docs_models and write_fakes
    stub_clients()
    names = defined_names(provider)
    namespace = runpy.run_path(str(provider), run_name="models")
    module = importlib.import_module(f"docs_models.{stand_in}")
    out = {
        "provider": {name: describe(namespace[name]) for name in names},
        "stand_in": {name: describe(getattr(module, name)) if hasattr(module, name) else {"kind": "missing"} for name in names},
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
