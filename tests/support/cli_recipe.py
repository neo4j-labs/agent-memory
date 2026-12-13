"""Run the published Relate push command against the disposable Neo4j fixture."""

import base64
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote, urlsplit

from conftest import NEO4J_AUTH, NEO4J_DATABASE


CLI = shutil.which("relate")
EXAMPLES = Path(__file__).resolve().parents[2] / "docs/modules/ROOT/examples/relate-cli"


async def push_recipe(target, directory, *, dry_run=False):
    """Check that the Query API sees the same store as the wiped Bolt fixture.

    For a nonstandard mapping, set NAM_TEST_NEO4J_HTTP_URI explicitly.
    The example expects a closed local store named work.rl in directory.
    """
    uri = os.environ.get("NAM_TEST_NEO4J_HTTP_URI", "http://127.0.0.1:7474")
    url = urlsplit(uri)
    assert url.scheme in ("http", "https") and url.hostname in ("localhost", "127.0.0.1", "::1")
    assert not (url.username or url.password or url.path or url.fragment or url.query)
    query = "MATCH (m:PipelineMeta {id:'store', workspaceId:''}) RETURN m.origin AS origin"
    [record] = await target.read(query, {})
    assert record["origin"]
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    api = connection(url.hostname, url.port, timeout=20)
    try:
        auth = base64.b64encode(":".join(NEO4J_AUTH).encode()).decode()
        api.request("POST", f"/db/{quote(NEO4J_DATABASE, safe='')}/query/v2", json.dumps({"statement": query}),
                    {"Authorization": "Basic " + auth, "Content-Type": "application/json"})
        reply = api.getresponse()
        assert reply.status in (200, 202)
        assert json.load(reply)["data"]["values"] == [[record["origin"]]], "Query API and Bolt stores differ"
    finally:
        api.close()
    args = ["sh", str(EXAMPLES / "push.sh")]
    if dry_run:
        args.append("--dry-run")
    env = {**os.environ, "NEO4J_URI": uri, "NEO4J_DATABASE": NEO4J_DATABASE,
           "NEO4J_USERNAME": NEO4J_AUTH[0], "NEO4J_PASSWORD": NEO4J_AUTH[1]}
    return subprocess.run(args, cwd=directory, env=env, check=True, capture_output=True, text=True, timeout=60)
