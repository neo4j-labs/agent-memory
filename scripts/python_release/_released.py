"""Run one check inside the released wheel's isolated Python environment."""

import dis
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
    program = args[0]
    report = Path.cwd() / "executed.json"
    executed = set()

    def trace(frame, event, arg):
        if frame.f_code.co_filename != program:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            executed.add((frame.f_code, frame.f_lasti))
        return trace

    # Python 3.12 requires opcode tracing on an existing frame at settrace time.
    sys._getframe().f_trace_opcodes = True
    sys.settrace(trace)
    try:
        runpy.run_path(program, run_name="__main__")
    finally:
        sys.settrace(None)
        # Columns distinguish e.g. a one-line function definition from its body.
        positions = {
            (instruction.positions.lineno, instruction.positions.col_offset)
            for code in {code for code, _ in executed}
            for instruction in dis.get_instructions(code)
            if (code, instruction.offset) in executed
            and instruction.positions.col_offset is not None
        }
        report.write_text(json.dumps(list(positions)))
elif action == "pytest":
    import pytest

    sys.exit(pytest.main(args))
