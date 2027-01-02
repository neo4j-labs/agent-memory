"""Plumbing shared by the notebooks in examples/: story data and printing helpers.

Nothing here makes a call a notebook teaches. A notebook calls the library itself, in its own
cells, and imports from here only what a reader need not read: the story's text, the cache
folder, a printing helper, the closing usage line. Each notebook says in its first cell what it
imports from here.

- `models`: the model-call cache the models cell uses (`model_caller`).
- `usage`: stage counts (`show_stage_usage`) and the last cell's `USAGE` line (`print_usage`).
- `plumbing`: what more than one notebook uses to host a server (`LoopbackServer`), search
  stored properties (`find_text`) and print a refusal (`refused`).
- `show`: printing helpers every notebook uses (`show_flush`; `show_hits` for search results;
  `show_context` for an assembled context; `show_rows` for the rows a `graph-view` cell reads). A helper only one notebook uses
  goes in a module of its own beside its story, not here.
- `stories`: one module per notebook with its conversations, runs and seed data.

It imports nothing from neo4j-graphrag or a model provider: the models cell builds the models.
"""

from support.models import cache_directory, model_caller
from support.plumbing import LoopbackServer, find_text, refused
from support.show import show_context, show_flush, show_hits, show_rows
from support.usage import USAGE_KEYS, print_usage, show_stage_usage, usage

__all__ = ["USAGE_KEYS", "LoopbackServer", "cache_directory", "find_text", "model_caller", "print_usage", "refused",
           "show_context", "show_flush", "show_hits", "show_rows", "show_stage_usage", "usage"]
