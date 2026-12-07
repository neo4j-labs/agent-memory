export NAM_TEST_NEO4J_URI=bolt://localhost:7687   # a database the run may wipe
export NAM_TEST_NEO4J_USER=neo4j
export NAM_TEST_NEO4J_PASSWORD=...
export NAM_TEST_NEO4J_DATABASE=neo4j
uv run python -m pytest -c conformance/pytest.ini --nam-backend=neo4j
