#!/usr/bin/env bash
# Checks how-to/migrate-from-0-8.adoc against a database the released package really wrote (#549, item 9).
# No model key: 0.8 gets a stand-in embedder and no extractor.
#
#   scripts/verify/from_0_8.sh [VERSION ...]      default: 0.8.0
#
# Needs Docker and uv. Starts two disposable Neo4j containers on ports 17687 and 17688, and removes them.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
here=$root/scripts/verify/from_0_8
image=neo4j:2026.10.2-community password=throwaway-db-pw
work=$(mktemp -d)
old=nam-verify-old new=nam-verify-new
export UV_PYTHON=${UV_PYTHON:-3.13}
trap 'docker rm -f "$old" "$new" > /dev/null 2>&1; rm -rf "$work"' EXIT

start() { # NAME PORT
  docker rm -f "$1" > /dev/null 2>&1 || true
  docker run -d --name "$1" -p "127.0.0.1:$2:7687" -e NEO4J_AUTH="neo4j/$password" "$image" > /dev/null
  for _ in $(seq 60); do
    docker exec "$1" cypher-shell -u neo4j -p "$password" 'RETURN 1' > /dev/null 2>&1 && return
    sleep 2
  done
  echo "Neo4j did not start: $1" >&2
  return 1
}

docker pull --quiet "$image" > /dev/null
status=0
uv sync --quiet --locked --extra relate --project "$root"
current() { uv run --quiet --no-sync --project "$root" python "$here/read_with_1_0.py" "$@" || status=1; }

for release in "${@:-0.8.0}"; do
  echo "== $release"
  uv venv --quiet "$work/$release"
  python=$work/$release/bin/python
  uv pip install --quiet --python "$python" "neo4j-agent-memory==$release"

  start "$old" 17687
  start "$new" 17688
  (cd "$work" && "$python" "$here/write_0_8.py" bolt://127.0.0.1:17687 "$password")
  current refuse bolt://127.0.0.1:17687 "$password"
  current copy bolt://127.0.0.1:17687 "$password" bolt://127.0.0.1:17688

  start "$old" 17687
  (cd "$work" && "$python" "$here/write_0_8.py" bolt://127.0.0.1:17687 "$password" --schema-only)
  current empty bolt://127.0.0.1:17687 "$password"

  echo "adapters installed where $release is"
  for adapter in langchain pydantic-ai; do
    uv pip install --quiet --python "$python" --no-sources "$root/integrations/$adapter"
    "$python" "$here/import_adapter.py" "$adapter" "$release" || status=1
  done
done
exit "$status"
