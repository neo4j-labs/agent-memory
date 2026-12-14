.DEFAULT_GOAL := help

.PHONY: help install test test-library test-tck test-langchain test-pydantic-ai test-examples \
	docs-install docs docs-browser docs-clean \
	ts-install ts-build ts-test ts-test-unit ts-test-integration ts-lint \
	ts-pack ts-clean build clean

help: ## List the available development targets
	@awk 'BEGIN { FS = ":.*?## "; printf "neo4j-agent-memory 1.0 development targets\n\n" } \
		/^[a-zA-Z0-9_-]+:.*?## / { printf "  %-24s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

install: ## Install the Python library, all extras and development dependencies
	uv sync --extra relate --extra tck --extra nams --extra server

test: install ## Run the Python tests on embedded Relate (the Neo4j half skips)
	NAM_TEST_NEO4J_URI=bolt://127.0.0.1:1 uv run pytest

test-library: ## Run the library suite exactly as Relate CI runs it
	UV_PYTHON=3.13 .github/scripts/run_suite.sh library relate

test-tck: ## Run the compliance-kit suite exactly as Relate CI runs it
	UV_PYTHON=3.13 .github/scripts/run_suite.sh tck relate

test-langchain: ## Run the LangChain adapter suite exactly as Relate CI runs it
	UV_PYTHON=3.13 .github/scripts/run_suite.sh langchain relate

test-pydantic-ai: ## Run the Pydantic AI adapter suite exactly as Relate CI runs it
	UV_PYTHON=3.13 .github/scripts/run_suite.sh pydantic-ai relate

test-examples: ## Run the example notebooks on the stand-in models, as Relate CI runs them
	UV_PYTHON=3.13 .github/scripts/run_suite.sh examples relate

docs-install: ## Install the documentation site's pinned Node dependencies
	npm ci --prefix docs

docs: docs-install ## Build the Antora documentation site
	cd docs && npm run build

docs-browser: docs ## Build the site and check its pages in headless Chrome
	cd docs && npm run test:browser

docs-clean: ## Remove the generated documentation site
	rm -rf docs/build

ts-install: ## Install the TypeScript client's pinned dependencies
	cd typescript && npm ci

ts-build: ts-install ## Build the TypeScript client
	cd typescript && npm run build

ts-test: ts-install ## Run the TypeScript unit and integration tests
	cd typescript && npm test

ts-test-unit: ts-install ## Run the TypeScript unit tests
	cd typescript && npm run test:unit

ts-test-integration: ts-install ## Run the TypeScript integration tests
	cd typescript && npm run test:integration

ts-lint: ts-install ## Type-check the TypeScript client and its tests
	cd typescript && npm run lint

ts-pack: ts-build ## Inspect the TypeScript package that npm would publish
	cd typescript && npm pack --dry-run

ts-clean: ## Remove generated TypeScript build artifacts
	rm -rf typescript/dist typescript/docs-api typescript/.tsbuildinfo

build: clean ## Build the Python source distribution and wheel
	uv build

clean: ## Remove Python build and test artifacts
	rm -rf dist build *.egg-info src/*.egg-info .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
