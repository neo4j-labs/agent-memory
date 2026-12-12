"""CLI commands for Neo4j Agent Memory entity extraction.

Usage:
    neo4j-agent-memory extract "John works at Acme Corp"
    echo "John works at Acme Corp" | neo4j-agent-memory extract -
    neo4j-agent-memory extract --file document.txt --format json
    neo4j-agent-memory schemas list
    neo4j-agent-memory stats
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar, cast

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from neo4j_agent_memory.extraction import (
    ExtractionResult,
    ExtractorBuilder,
    list_schemas,
)
from neo4j_agent_memory.ontology import load_ontology
from neo4j_agent_memory.schema import (
    EntitySchemaConfig,
    EntityTypeConfig,
    load_schema_from_file,
)

console = Console()
error_console = Console(stderr=True)


_T = TypeVar("_T")


def run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine synchronously."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context — create a new loop in a thread
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            # pool.submit's ParamSpec cannot unify asyncio.run's private _T with our
            # _T@run_async.  Cast coro to Any at this genuine external boundary.
            return cast(_T, pool.submit(asyncio.run, cast(Any, coro)).result())
    else:
        return asyncio.run(coro)


def format_entities_table(result: ExtractionResult) -> Table:
    """Format extraction result as a Rich table."""
    table = Table(title="Extracted Entities")
    table.add_column("Type", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Confidence", style="yellow", justify="right")
    table.add_column("Attributes", style="dim")

    for entity in result.entities:
        attrs = entity.attributes or {}
        attrs_str = json.dumps(attrs) if attrs else ""
        table.add_row(
            entity.type,
            entity.name,
            f"{entity.confidence:.2f}" if entity.confidence else "N/A",
            attrs_str[:50] + "..." if len(attrs_str) > 50 else attrs_str,
        )

    return table


def format_relations_table(result: ExtractionResult) -> Table:
    """Format extraction relations as a Rich table."""
    table = Table(title="Extracted Relations")
    table.add_column("Source", style="cyan")
    table.add_column("Relation", style="magenta")
    table.add_column("Target", style="green")
    table.add_column("Confidence", style="yellow", justify="right")

    for rel in result.relations:
        table.add_row(
            rel.source,
            rel.relation_type,
            rel.target,
            f"{rel.confidence:.2f}" if rel.confidence else "N/A",
        )

    return table


def format_preferences_table(result: ExtractionResult) -> Table:
    """Format extraction preferences as a Rich table."""
    table = Table(title="Extracted Preferences")
    table.add_column("Category", style="cyan")
    table.add_column("Preference", style="green")
    table.add_column("Confidence", style="yellow", justify="right")

    for pref in result.preferences:
        table.add_row(
            pref.category,
            pref.preference,
            f"{pref.confidence:.2f}" if pref.confidence else "N/A",
        )

    return table


def result_to_dict(result: ExtractionResult) -> dict[str, Any]:
    """Convert extraction result to a dictionary for JSON output."""
    return {
        "entities": [
            {
                "type": e.type,
                "name": e.name,
                "confidence": e.confidence,
                "attributes": e.attributes,
            }
            for e in result.entities
        ],
        "relations": [
            {
                "source": r.source,
                "relation_type": r.relation_type,
                "target": r.target,
                "confidence": r.confidence,
                "attributes": r.attributes if hasattr(r, "attributes") else {},
            }
            for r in result.relations
        ],
        "preferences": [
            {
                "category": p.category,
                "preference": p.preference,
                "confidence": p.confidence,
            }
            for p in result.preferences
        ],
        "source_text": result.source_text,
    }


@click.group()
@click.version_option()
def cli() -> None:
    """Neo4j Agent Memory - Entity Extraction CLI.

    Extract entities, relations, and preferences from text using
    GLiNER2.5 and LLM-based extractors.
    """
    pass


@cli.command()
@click.argument("text", required=False)
@click.option(
    "-f",
    "--file",
    type=click.Path(exists=True, path_type=Path),
    help="Read text from a file instead of argument.",
)
@click.option(
    "--format",
    "-o",
    type=click.Choice(["table", "json", "jsonl"]),
    default="table",
    help="Output format (default: table).",
)
@click.option(
    "--schema",
    type=click.Path(exists=True, path_type=Path),
    help="Path to an EntitySchemaConfig YAML file.",
)
@click.option(
    "--ontology",
    type=click.Path(exists=True, path_type=Path),
    help="Path to an ontology document (JSON or YAML) to extract against.",
)
@click.option(
    "--gliner-schema",
    type=click.Choice(list_schemas()),
    default=None,
    help="Built-in domain schema for the GLiNER2.5 extractor.",
)
@click.option(
    "--entity-types",
    "-e",
    multiple=True,
    help="Entity types to extract (can be specified multiple times).",
)
@click.option(
    "--extractor",
    type=click.Choice(["gliner", "llm", "hybrid"]),
    default="gliner",
    help="Extractor to use (default: gliner, i.e. GLiNER2.5).",
)
@click.option(
    "--model",
    default=None,
    help="Model name for the GLiNER2.5 or LLM extractor "
    "(GLiNER2.5 default: fastino/gliner2.5-base-v1).",
)
@click.option(
    "--relations/--no-relations",
    default=True,
    help="Extract relations between entities.",
)
@click.option(
    "--preferences/--no-preferences",
    default=False,
    help="Extract preferences/sentiments.",
)
@click.option(
    "--confidence-threshold",
    type=float,
    default=0.5,
    help="Minimum confidence threshold (default: 0.5).",
)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    help="Suppress progress output.",
)
def extract(
    text: str | None,
    file: Path | None,
    format: str,
    schema: Path | None,
    ontology: Path | None,
    gliner_schema: str | None,
    entity_types: tuple[str, ...],
    extractor: str,
    model: str | None,
    relations: bool,
    preferences: bool,
    confidence_threshold: float,
    quiet: bool,
) -> None:
    """Extract entities from text.

    TEXT can be provided as an argument, from a file (--file), or piped via stdin.
    Use "-" as TEXT to read from stdin.

    Examples:

        neo4j-agent-memory extract "John works at Acme Corp"

        echo "John works at Acme Corp" | neo4j-agent-memory extract -

        neo4j-agent-memory extract --file document.txt --format json

        neo4j-agent-memory extract "..." --entity-types Person --entity-types Organization

        neo4j-agent-memory extract "..." --gliner-schema podcast

        neo4j-agent-memory extract "..." --ontology my-ontology.yaml
    """
    # Get text from argument, file, or stdin
    if text == "-" or (text is None and file is None and not sys.stdin.isatty()):
        text = sys.stdin.read()
    elif file:
        text = file.read_text()
    elif text is None:
        error_console.print("[red]Error:[/red] No text provided. Use --help for usage.")
        sys.exit(1)

    # Narrow: all branches above either assign text or call sys.exit(1).
    assert isinstance(text, str)  # type narrowing for ty — sys.exit() is not NoReturn in stubs

    if not text.strip():
        error_console.print("[red]Error:[/red] Empty text provided.")
        sys.exit(1)

    # Capture the narrowed str for the inner closure so ty sees str, not str|None.
    text_str: str = text

    async def do_extract() -> ExtractionResult:
        # Build the extractor. The schema flags below only say *what* to extract
        # against; --extractor alone decides which stages run, so
        # `--extractor llm --ontology x.yaml` is an LLM-only run whose prompt
        # carries the ontology.
        builder = ExtractorBuilder()

        if ontology:
            builder = builder.with_ontology(load_ontology(ontology))
        elif schema:
            schema_config = load_schema_from_file(schema)
            builder = builder.with_schema(schema_config)
        elif entity_types:
            # Create a simple schema with the specified types
            schema_config = EntitySchemaConfig(
                name="cli_schema",
                entity_types=[EntityTypeConfig(name=et) for et in entity_types],
            )
            builder = builder.with_schema(schema_config)

        # Configure extractor type
        if extractor == "gliner":
            if gliner_schema:
                builder = builder.with_gliner_schema(gliner_schema, model=model)
            else:
                builder = builder.with_gliner(model_name=model)
        elif extractor == "llm":
            if model:
                builder = builder.with_llm(model=model)
            else:
                builder = builder.with_llm()
        elif extractor == "hybrid":
            builder = builder.with_gliner()
            if model:
                builder = builder.with_llm(model=model)
            else:
                builder = builder.with_llm()

        # Set confidence threshold
        builder = builder.with_confidence_threshold(confidence_threshold)
        builder = builder.extract_relations(relations)

        ext = builder.build()

        # Run extraction
        result = await ext.extract(
            text_str,
            extract_relations=relations,
            extract_preferences=preferences,
        )

        return result

    # Run with progress indicator
    if quiet or format in ("json", "jsonl"):
        result = run_async(do_extract())
    else:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Extracting entities...", total=None)
            result = run_async(do_extract())

    # Output results
    if format == "json":
        click.echo(json.dumps(result_to_dict(result), indent=2))
    elif format == "jsonl":
        # Output each entity as a separate JSON line
        for entity in result.entities:
            click.echo(
                json.dumps(
                    {
                        "type": "entity",
                        "data": {
                            "type": entity.type,
                            "name": entity.name,
                            "confidence": entity.confidence,
                            "attributes": entity.attributes,
                        },
                    }
                )
            )
        for rel in result.relations:
            click.echo(
                json.dumps(
                    {
                        "type": "relation",
                        "data": {
                            "source": rel.source,
                            "relation_type": rel.relation_type,
                            "target": rel.target,
                            "confidence": rel.confidence,
                        },
                    }
                )
            )
        for pref in result.preferences:
            click.echo(
                json.dumps(
                    {
                        "type": "preference",
                        "data": {
                            "category": pref.category,
                            "preference": pref.preference,
                            "confidence": pref.confidence,
                        },
                    }
                )
            )
    else:
        # Table format
        if result.entities:
            console.print(format_entities_table(result))
        else:
            console.print("[dim]No entities extracted.[/dim]")

        if relations and result.relations:
            console.print()
            console.print(format_relations_table(result))

        if preferences and result.preferences:
            console.print()
            console.print(format_preferences_table(result))

        # Summary
        console.print()
        console.print(
            f"[dim]Extracted {len(result.entities)} entities, "
            f"{len(result.relations)} relations, "
            f"{len(result.preferences)} preferences[/dim]"
        )


@cli.group()
def schemas() -> None:
    """Manage extraction schemas."""
    pass


@schemas.command("list")
@click.option(
    "--format",
    "-o",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format.",
)
@click.option(
    "--uri",
    envvar="NEO4J_URI",
    default="bolt://localhost:7687",
    help="Neo4j URI (default: bolt://localhost:7687 or NEO4J_URI env var).",
)
@click.option(
    "--user",
    envvar="NEO4J_USER",
    default="neo4j",
    help="Neo4j username (default: neo4j or NEO4J_USER env var).",
)
@click.option(
    "--password",
    envvar="NEO4J_PASSWORD",
    help="Neo4j password (or NEO4J_PASSWORD env var).",
)
def schemas_list(format: str, uri: str, user: str, password: str | None) -> None:
    """List saved schemas from Neo4j."""
    if not password:
        error_console.print(
            "[red]Error:[/red] Neo4j password required. Set NEO4J_PASSWORD or use --password."
        )
        sys.exit(1)

    from pydantic import SecretStr

    from neo4j_agent_memory.config.settings import Neo4jConfig
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.schema import SchemaListItem, SchemaManager

    # ty does not recognise sys.exit() as NoReturn; assert narrows cleanly.
    assert password is not None

    async def do_list() -> list[SchemaListItem]:
        config = Neo4jConfig(uri=uri, username=user, password=SecretStr(password))
        async with Neo4jClient(config) as client:
            manager = SchemaManager(client)
            return await manager.list_schemas()

    try:
        schema_list = run_async(do_list())
    except Exception as e:
        error_console.print(f"[red]Error connecting to Neo4j:[/red] {e}")
        sys.exit(1)

    if format == "json":
        click.echo(
            json.dumps(
                [
                    {
                        "name": s.name,
                        "latest_version": s.latest_version,
                        "is_active": s.is_active,
                        "version_count": s.version_count,
                        "description": s.description,
                    }
                    for s in schema_list
                ],
                indent=2,
            )
        )
    else:
        if not schema_list:
            console.print("[dim]No schemas found.[/dim]")
            return

        table = Table(title="Saved Schemas")
        table.add_column("Name", style="cyan")
        table.add_column("Version", style="green")
        table.add_column("Active", style="yellow")
        table.add_column("Versions", style="dim")

        for s in schema_list:
            table.add_row(
                s.name,
                s.latest_version,
                "✓" if s.is_active else "",
                str(s.version_count),
            )

        console.print(table)


@schemas.command("show")
@click.argument("name")
@click.option(
    "--version",
    "-v",
    help="Schema version (default: active version).",
)
@click.option(
    "--format",
    "-o",
    type=click.Choice(["yaml", "json"]),
    default="yaml",
    help="Output format.",
)
@click.option(
    "--uri",
    envvar="NEO4J_URI",
    default="bolt://localhost:7687",
    help="Neo4j URI.",
)
@click.option(
    "--user",
    envvar="NEO4J_USER",
    default="neo4j",
    help="Neo4j username.",
)
@click.option(
    "--password",
    envvar="NEO4J_PASSWORD",
    help="Neo4j password.",
)
def schemas_show(
    name: str, version: str | None, format: str, uri: str, user: str, password: str | None
) -> None:
    """Show details of a saved schema."""
    if not password:
        error_console.print("[red]Error:[/red] Neo4j password required.")
        sys.exit(1)

    from pydantic import SecretStr

    from neo4j_agent_memory.config.settings import Neo4jConfig
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.schema import SchemaManager

    # ty does not recognise sys.exit() as NoReturn; assert narrows cleanly.
    assert password is not None

    async def do_show() -> EntitySchemaConfig | None:
        config = Neo4jConfig(uri=uri, username=user, password=SecretStr(password))
        async with Neo4jClient(config) as client:
            manager = SchemaManager(client)
            if version:
                return await manager.load_schema_version(name, version)
            return await manager.load_schema(name)

    try:
        schema_config = run_async(do_show())
    except Exception as e:
        error_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    if not schema_config:
        error_console.print(f"[red]Error:[/red] Schema '{name}' not found.")
        sys.exit(1)

    # ty does not recognise sys.exit() as NoReturn; assert narrows cleanly.
    assert schema_config is not None

    if format == "json":
        click.echo(json.dumps(schema_config.model_dump(), indent=2))
    else:
        # YAML output
        import yaml

        click.echo(yaml.dump(schema_config.model_dump(), default_flow_style=False, sort_keys=False))


@schemas.command("validate")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
def schemas_validate(file: Path) -> None:
    """Validate a schema YAML file."""
    try:
        schema = load_schema_from_file(file)
        console.print(f"[green]✓[/green] Schema '{schema.name}' is valid.")
        entity_type_names = [et.name for et in schema.entity_types]
        console.print(f"  Entity types: {', '.join(entity_type_names)}")
        if schema.relation_types:
            relation_type_names = [rt.name for rt in schema.relation_types]
            console.print(f"  Relation types: {', '.join(relation_type_names)}")
    except Exception as e:
        error_console.print(f"[red]✗ Invalid schema:[/red] {e}")
        sys.exit(1)


@cli.group()
def ontology() -> None:
    """Validate and compile ontology documents."""
    pass


@ontology.command("validate")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
def ontology_validate(file: Path) -> None:
    """Validate an ontology document (.json/.yaml).

    Loads the file through ``load_ontology`` — so an ``EntitySchemaConfig``
    file is accepted and converted — then reports everything
    ``OntologyDocument.validate_structure()`` finds. Exits 1 on any problem.
    """
    try:
        doc = load_ontology(file)
    except Exception as e:
        error_console.print(f"[red]✗ Could not load ontology:[/red] {e}")
        sys.exit(1)

    problems = doc.validate_structure()
    if problems:
        error_console.print(
            f"[red]✗ Ontology '{doc.domain.name}' has {len(problems)} problem(s):[/red]"
        )
        for problem in problems:
            error_console.print(f"  - {problem}")
        sys.exit(1)

    console.print(f"[green]✓[/green] Ontology '{doc.domain.name}' is valid.")
    console.print(f"  Entity types: {', '.join(doc.labels()) or '(none)'}")
    relation_types = doc.relationship_types()
    if relation_types:
        console.print(f"  Relationship types: {', '.join(relation_types)}")
    console.print(f"  Relationship patterns: {len(doc.relationships)}")


@ontology.command("compile")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
def ontology_compile(file: Path) -> None:
    """Compile an ontology into the GLiNER2.5 JointIE schema and print it.

    Useful while authoring: it shows exactly which entity labels and typed
    relationships the model will decode against. Requires ``gliner2``.
    """
    from neo4j_agent_memory.ontology import compile_joint_schema

    try:
        doc = load_ontology(file)
    except Exception as e:
        error_console.print(f"[red]✗ Could not load ontology:[/red] {e}")
        sys.exit(1)

    try:
        schema = compile_joint_schema(doc)
    except ImportError:
        error_console.print(
            "[red]✗ gliner2 is not installed.[/red] Install with: "
            # Escaped: Rich would read the bare brackets as markup and drop them.
            'pip install "neo4j-agent-memory\\[gliner2]"'
        )
        sys.exit(1)
    except ValueError as e:
        error_console.print(f"[red]✗ Could not compile ontology:[/red] {e}")
        sys.exit(1)

    click.echo(json.dumps(schema.to_dict(), indent=2, default=str))


@cli.command()
@click.option(
    "--format",
    "-o",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format.",
)
@click.option(
    "--uri",
    envvar="NEO4J_URI",
    default="bolt://localhost:7687",
    help="Neo4j URI.",
)
@click.option(
    "--user",
    envvar="NEO4J_USER",
    default="neo4j",
    help="Neo4j username.",
)
@click.option(
    "--password",
    envvar="NEO4J_PASSWORD",
    help="Neo4j password.",
)
def stats(format: str, uri: str, user: str, password: str | None) -> None:
    """Show extraction statistics from Neo4j.

    Displays counts of entities, relations, and extractors stored in the database.
    """
    if not password:
        error_console.print(
            "[red]Error:[/red] Neo4j password required. Set NEO4J_PASSWORD or use --password."
        )
        sys.exit(1)

    from pydantic import SecretStr

    from neo4j_agent_memory.config.settings import Neo4jConfig
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.memory import LongTermMemory

    # ty does not recognise sys.exit() as NoReturn; assert narrows cleanly.
    assert password is not None

    async def do_stats() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        config = Neo4jConfig(uri=uri, username=user, password=SecretStr(password))
        async with Neo4jClient(config) as client:
            memory = LongTermMemory(client)
            extraction_stats = await memory.get_extraction_stats()
            extractor_stats = await memory.get_extractor_stats()
            return extraction_stats, extractor_stats

    try:
        extraction_stats, extractor_stats = run_async(do_stats())
    except Exception as e:
        error_console.print(f"[red]Error connecting to Neo4j:[/red] {e}")
        sys.exit(1)

    if format == "json":
        click.echo(
            json.dumps(
                {
                    "extraction_stats": extraction_stats,
                    "extractor_stats": extractor_stats,
                },
                indent=2,
            )
        )
    else:
        # Overview panel
        console.print(
            Panel(
                f"[cyan]Entities:[/cyan] {extraction_stats.get('total_entities', 0)}\n"
                f"[cyan]With Provenance:[/cyan] {extraction_stats.get('entities_with_provenance', 0)}\n"
                f"[cyan]Extractors:[/cyan] {extraction_stats.get('total_extractors', 0)}",
                title="Extraction Statistics",
            )
        )

        # Entity types breakdown
        entity_types = extraction_stats.get("entity_types", {})
        if entity_types:
            console.print()
            table = Table(title="Entities by Type")
            table.add_column("Type", style="cyan")
            table.add_column("Count", style="green", justify="right")

            for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
                table.add_row(etype, str(count))

            console.print(table)

        # Extractor breakdown
        if extractor_stats:
            console.print()
            table = Table(title="Extractors")
            table.add_column("Name", style="cyan")
            table.add_column("Version", style="dim")
            table.add_column("Entities", style="green", justify="right")

            for ext in extractor_stats:
                table.add_row(
                    ext.get("name", "Unknown"),
                    ext.get("version") or "N/A",
                    str(ext.get("entity_count", 0)),
                )

            console.print(table)


@cli.group()
def mcp() -> None:
    """MCP (Model Context Protocol) server commands.

    Start an MCP server that exposes memory tools, resources, and prompts
    for Claude Desktop, Claude Code, Cursor, and other MCP-compatible hosts.
    """
    pass


@mcp.command("serve")
@click.option(
    "--uri",
    envvar="NEO4J_URI",
    default="bolt://localhost:7687",
    help="Neo4j connection URI.",
)
@click.option(
    "--user",
    envvar="NEO4J_USER",
    default="neo4j",
    help="Neo4j username.",
)
@click.option(
    "--password",
    envvar="NEO4J_PASSWORD",
    help="Neo4j password (or NEO4J_PASSWORD env var).",
)
@click.option(
    "--database",
    envvar="NEO4J_DATABASE",
    default="neo4j",
    help="Neo4j database name.",
)
@click.option(
    "--transport",
    type=click.Choice(["stdio", "http", "streamable-http", "sse"]),
    default="stdio",
    help=(
        "MCP transport (default: stdio). 'http' is Streamable HTTP; "
        "'streamable-http' is a synonym. 'sse' is deprecated and serves "
        "Streamable HTTP with a warning."
    ),
)
@click.option(
    "--host",
    default="127.0.0.1",
    help="Host to bind for --transport http (use 0.0.0.0 to expose it).",
)
@click.option(
    "--port",
    type=int,
    default=8080,
    help="Port to bind for --transport http. The MCP endpoint is /mcp.",
)
@click.option(
    "--profile",
    type=click.Choice(["core", "extended"]),
    default="extended",
    help="Tool profile: core (6 tools) or extended (16 tools on bolt, 20 on NAMS).",
)
@click.option(
    "--session-strategy",
    type=click.Choice(["per_conversation", "per_day", "persistent"]),
    default="per_conversation",
    help="Session identity strategy.",
)
@click.option(
    "--user-id",
    envvar="MCP_USER_ID",
    default=None,
    help="User ID for per_day/persistent session strategies.",
)
@click.option(
    "--observation-threshold",
    type=int,
    default=30000,
    help="Token threshold for observational memory compression.",
)
@click.option(
    "--no-auto-preferences",
    is_flag=True,
    default=False,
    help="Disable automatic preference detection.",
)
@click.option(
    "--no-parent-death-check",
    is_flag=True,
    default=False,
    help="Disable parent-death detection on stdio transport.",
)
@click.option(
    "--parent-death-poll-interval",
    type=click.FloatRange(min=0.0, min_open=True),
    default=5.0,
    help="Seconds between parent-process checks; must be greater than 0 (default: 5.0).",
)
@click.option(
    "--allow-origin",
    multiple=True,
    help=(
        "Trusted browser CORS origin; repeat for multiple origins. "
        "CORS is disabled by default. Use '*' only for development."
    ),
)
@click.option(
    "--stateless",
    is_flag=True,
    default=False,
    help="Use stateless HTTP without MCP session tracking.",
)
@click.option(
    "--llm",
    envvar="NAM_LLM",
    default=None,
    help=(
        "LLM provider string (e.g. 'openai/gpt-4o-mini', "
        "'anthropic/claude-3-5-sonnet-latest', 'ollama/llama3.2'). "
        "Resolved via neo4j_agent_memory.llm.from_provider."
    ),
)
@click.option(
    "--llm-api-key",
    envvar="NAM_LLM_API_KEY",
    default=None,
    help="API key for the LLM provider (overrides provider-default env var).",
)
@click.option(
    "--llm-api-base",
    default=None,
    help=(
        "Base URL for the LLM provider (e.g. for vLLM, Ollama, or an "
        "internal endpoint). Passed through to the adapter constructor."
    ),
)
@click.option(
    "--embedding",
    envvar="NAM_EMBEDDING",
    default=None,
    help=(
        "Embedding provider string (e.g. 'openai/text-embedding-3-small', "
        "'BAAI/bge-small-en-v1.5'). Resolved via from_provider."
    ),
)
@click.option(
    "--embedding-dimensions",
    type=int,
    default=None,
    help="Embedding dimensions override (for models not in the defaults table).",
)
@click.option(
    "--backend",
    type=click.Choice(["bolt", "nams"]),
    default=None,
    envvar="NAM_BACKEND",
    help=(
        "Storage backend (v0.4). 'bolt' uses direct Neo4j; 'nams' uses the "
        "hosted Neo4j Agent Memory Service REST API. Defaults to NAMS if "
        "MEMORY_API_KEY is set, otherwise bolt."
    ),
)
@click.option(
    "--api-key",
    envvar="MEMORY_API_KEY",
    default=None,
    help="NAMS API key (or set MEMORY_API_KEY env var). Required when --backend=nams.",
)
@click.option(
    "--endpoint",
    envvar="MEMORY_ENDPOINT",
    default=None,
    help=(
        "NAMS endpoint base URL. Defaults to MEMORY_ENDPOINT env var, or "
        "https://memory.neo4jlabs.com/v1 when neither is set."
    ),
)
def mcp_serve(
    uri: str,
    user: str,
    password: str | None,
    database: str,
    transport: str,
    host: str,
    port: int,
    profile: str,
    session_strategy: str,
    user_id: str | None,
    observation_threshold: int,
    no_auto_preferences: bool,
    no_parent_death_check: bool,
    parent_death_poll_interval: float,
    allow_origin: tuple[str, ...],
    stateless: bool,
    llm: str | None,
    llm_api_key: str | None,
    llm_api_base: str | None,
    embedding: str | None,
    embedding_dimensions: int | None,
    backend: str | None,
    api_key: str | None,
    endpoint: str | None,
) -> None:
    """Start the MCP server for Claude Desktop and other MCP hosts.

    The server exposes memory tools, resources, and prompts via the
    Model Context Protocol. Use stdio transport for Claude Desktop
    and Streamable HTTP for network deployments.

    \b
    Examples:
        # Start with stdio transport (for Claude Desktop)
        neo4j-agent-memory mcp serve --password mypassword

    \b
        # Start with Streamable HTTP on port 8080
        neo4j-agent-memory mcp serve --transport http --port 8080

    \b
        # Start with core profile (fewer tools, less context overhead)
        neo4j-agent-memory mcp serve --profile core
    """
    if transport == "sse":
        error_console.print(
            "[yellow]Warning:[/yellow] --transport sse is deprecated. The MCP spec "
            "replaced HTTP+SSE with Streamable HTTP; serving Streamable HTTP "
            "instead. Use --transport http."
        )

    # Resolve backend: explicit --backend wins; otherwise infer from env.
    resolved_backend = backend or ("nams" if api_key else "bolt")

    if resolved_backend == "nams":
        if not api_key:
            error_console.print(
                "[red]Error:[/red] NAMS backend requires an API key. "
                "Set MEMORY_API_KEY or use --api-key."
            )
            sys.exit(1)
    else:
        # bolt: password required, api-key irrelevant.
        if not password:
            error_console.print(
                "[red]Error:[/red] Neo4j password required. Set NEO4J_PASSWORD or use --password."
            )
            sys.exit(1)
        if api_key:
            error_console.print(
                "[yellow]Warning:[/yellow] --api-key is set but --backend is bolt; ignoring."
            )

    try:
        from neo4j_agent_memory.mcp.server import run_server
    except ImportError:
        error_console.print(
            "[red]Error:[/red] MCP dependencies not installed. "
            "Install with: pip install neo4j-agent-memory[mcp]"
        )
        sys.exit(1)

    # Windows deadlock guard: when a local sentence-transformers embedder is
    # configured, import its native stack (scipy/torch) up-front on the main
    # thread, before the event loop starts. Importing it lazily inside the
    # running loop on the first embed() call deadlocks in the Windows DLL loader
    # lock (see SentenceTransformerEmbedder / preload()). No-op for cloud
    # embedders and when sentence-transformers isn't installed.
    if embedding:
        from neo4j_agent_memory.embeddings.sentence_transformers import preload
        from neo4j_agent_memory.llm.adapters.sentence_transformers import (
            SentenceTransformersProvider,
        )
        from neo4j_agent_memory.llm.factory import from_provider

        try:
            resolved_embedder = from_provider(embedding, kind="embedding")
        except Exception:
            resolved_embedder = None
        if isinstance(resolved_embedder, SentenceTransformersProvider):
            preload()

    asyncio.run(
        run_server(
            neo4j_uri=uri,
            neo4j_user=user,
            neo4j_password=password or "",
            neo4j_database=database,
            transport=transport,
            host=host,
            port=port,
            profile=profile,
            session_strategy=session_strategy,
            user_id=user_id,
            observation_threshold=observation_threshold,
            auto_preferences=not no_auto_preferences,
            parent_death_check=not no_parent_death_check,
            parent_death_poll_interval=parent_death_poll_interval,
            allow_origins=list(allow_origin) if allow_origin else None,
            stateless_http=stateless,
            llm=llm,
            llm_api_key=llm_api_key,
            llm_api_base=llm_api_base,
            embedding=embedding,
            embedding_dimensions=embedding_dimensions,
            backend=resolved_backend,
            nams_api_key=api_key,
            nams_endpoint=endpoint,
        )
    )


def main() -> None:
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
