"""Run one check inside the released wheel's isolated Python environment."""

import json
import runpy
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

root, version, action, *args = sys.argv[1:]
checkout = Path(root).resolve()
if action == "run":
    sys.path.insert(0, str(Path(args[0]).parent))

import neo4j_agent_memory as sdk  # noqa: E402

dist = distribution("neo4j-agent-memory")
origin = Path(sdk.__file__).resolve()
site = Path(sysconfig.get_path("purelib")).resolve()
print(f"{dist.version} from {origin}", flush=True)
if (
    origin.is_relative_to(checkout)
    or not origin.is_relative_to(site)
    or origin != dist.locate_file("neo4j_agent_memory/__init__.py").resolve()
    or json.loads(dist.read_text("direct_url.json") or "{}").get("dir_info", {}).get("editable")
):
    sys.exit(91)
if dist.version != version or getattr(sdk, "__version__", version) != version:
    sys.exit("wrong released version")
if action == "run":
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
elif action == "pytest":
    import pytest

    sys.exit(pytest.main(args))
