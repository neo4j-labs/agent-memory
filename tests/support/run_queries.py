"""Run keyset and detail query shapes for the plan gate."""
from datetime import datetime, timezone

from neo4j_agent_memory._scope_filter import run_query


def run_targets():
    for mode in ("list", "get", "aggregate"):
        for shape, wildcard, agent in (("user", False, False), ("workspace", True, False), ("agent", True, True)):
            for after in ((False, True) if mode == "list" else (False,)):
                params = {"excluded": []}
                if not wildcard:
                    params["userId"] = "u7"
                if agent:
                    params.update(agentId="agent", exactUsers=[])
                if mode == "list":
                    params["limit"] = 50
                elif mode == "get":
                    params["conversationId"] = "u7-c1"
                if after:
                    params.update(afterTime=datetime(2026, 1, 1, tzinfo=timezone.utc), afterId="u7-c1")
                yield ("runs." + mode, shape + (" after" if after else ""),
                       run_query(mode=mode, exact=True, wildcard=wildcard, agent=agent, after=after), params)
