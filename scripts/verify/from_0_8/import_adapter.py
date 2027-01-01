"""An adapter installed where 0.8 is: 0.8 stays, and importing the adapter fails as the page says."""

import importlib
import sys
from importlib.metadata import version

module, kept = "neo4j_agent_memory_" + sys.argv[1].replace("-", "_"), version("neo4j-agent-memory")
try:
    importlib.import_module(module)
    said = "it imports"
except ImportError as error:
    said = f"{type(error).__name__}: {error}"
ok = kept == sys.argv[2] and said == "ModuleNotFoundError: No module named 'neo4j_agent_memory.api'"
print("ok  " if ok else "FAIL", f"{module}: {kept} stays, then {said}")
sys.exit(not ok)
