uv run python -m pytest -c conformance/pytest.ini --nam-backend=relate \
  --json-report --json-report-file=results.json
uv run tck results.json --name neo4j-agent-memory --html report.html
