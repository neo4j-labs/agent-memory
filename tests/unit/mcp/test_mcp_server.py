"""Unit tests for FastMCP server creation and configuration."""

from unittest.mock import AsyncMock, MagicMock

import pytest


class TestCreateMCPServer:
    """Tests for the create_mcp_server factory function."""

    def test_create_mcp_server_returns_fastmcp_instance(self):
        """Test that create_mcp_server returns a FastMCP server."""
        from fastmcp import FastMCP

        from neo4j_agent_memory.mcp.server import create_mcp_server

        server = create_mcp_server()
        assert isinstance(server, FastMCP)

    def test_create_mcp_server_default_name(self):
        """Test that the default server name is 'neo4j-agent-memory'."""
        from neo4j_agent_memory.mcp.server import create_mcp_server

        server = create_mcp_server()
        assert server.name == "neo4j-agent-memory"

    def test_create_mcp_server_custom_name(self):
        """Test that a custom server name can be provided."""
        from neo4j_agent_memory.mcp.server import create_mcp_server

        server = create_mcp_server(server_name="custom-server")
        assert server.name == "custom-server"

    def test_create_mcp_server_with_settings_is_configured(self):
        """Test that a server created with settings is a valid FastMCP instance."""
        from fastmcp import FastMCP

        from neo4j_agent_memory.mcp.server import create_mcp_server

        mock_settings = MagicMock()
        server = create_mcp_server(settings=mock_settings)
        assert isinstance(server, FastMCP)
        assert server.name == "neo4j-agent-memory"

    def test_create_mcp_server_without_settings_registers_tools(self):
        """Test that a server without settings has tools registered and accessible."""
        import asyncio

        from fastmcp import Client

        from neo4j_agent_memory.mcp.server import create_mcp_server

        server = create_mcp_server()

        async def _check():
            async with Client(server) as client:
                tools = await client.list_tools()
                # Extended profile (default) registers 16 tools
                assert len(tools) == 16

        asyncio.run(_check())

    def test_create_mcp_server_core_profile(self):
        """Test that core profile registers 6 tools."""
        import asyncio

        from fastmcp import Client

        from neo4j_agent_memory.mcp.server import create_mcp_server

        server = create_mcp_server(profile="core")

        async def _check():
            async with Client(server) as client:
                tools = await client.list_tools()
                assert len(tools) == 6

        asyncio.run(_check())


class TestNeo4jMemoryMCPServerBackwardCompat:
    """Tests for backward-compatible Neo4jMemoryMCPServer wrapper."""

    def test_neo4j_memory_mcp_server_accepts_client(self):
        """Test that Neo4jMemoryMCPServer can be created with a pre-connected client."""
        from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer

        mock_client = MagicMock()
        server = Neo4jMemoryMCPServer(mock_client)
        assert server._client is mock_client

    def test_neo4j_memory_mcp_server_has_mcp_attribute(self):
        """Test that the wrapper exposes the underlying FastMCP instance."""
        from fastmcp import FastMCP

        from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer

        mock_client = MagicMock()
        server = Neo4jMemoryMCPServer(mock_client)
        assert isinstance(server._mcp, FastMCP)

    def test_neo4j_memory_mcp_server_default_name(self):
        """Test the default server name in backward-compat mode."""
        from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer

        mock_client = MagicMock()
        server = Neo4jMemoryMCPServer(mock_client)
        assert server._mcp.name == "neo4j-agent-memory"

    def test_neo4j_memory_mcp_server_custom_name(self):
        """Test custom server name in backward-compat mode."""
        from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer

        mock_client = MagicMock()
        server = Neo4jMemoryMCPServer(mock_client, server_name="custom")
        assert server._mcp.name == "custom"


class TestCLIEntryPoint:
    """Tests for the CLI entry point."""

    def test_main_function_exists(self):
        """Test that main() is importable."""
        from neo4j_agent_memory.mcp.server import main

        assert callable(main)

    def test_run_server_function_exists(self):
        """Test that run_server() is importable."""
        from neo4j_agent_memory.mcp.server import run_server

        assert callable(run_server)


class TestModuleExports:
    """Tests for module-level exports."""

    def test_init_exports_create_mcp_server(self):
        """Test that create_mcp_server is exported from __init__."""
        from neo4j_agent_memory.mcp import create_mcp_server

        assert callable(create_mcp_server)

    def test_init_exports_neo4j_memory_mcp_server(self):
        """Test that Neo4jMemoryMCPServer is exported from __init__."""
        from neo4j_agent_memory.mcp import Neo4jMemoryMCPServer

        assert Neo4jMemoryMCPServer is not None


class TestRunServerProviderKwargs:
    """Tests provider-specific kwargs handling in run_server()."""

    async def test_run_server_passes_openai_llm_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.llm as llm_mod
        import neo4j_agent_memory.mcp.server as server_mod

        captured: dict[str, object] = {}
        created_provider = object()
        fake_server = MagicMock()
        fake_server.run_async = AsyncMock()
        created_settings: list[object] = []

        def fake_from_provider(model: str, *, kind: str = "llm", **kwargs: object) -> object:
            captured["model"] = model
            captured["kind"] = kind
            captured["kwargs"] = kwargs
            return created_provider

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(llm_mod, "from_provider", fake_from_provider)
        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)

        def fake_create_mcp_server(settings, *_args, **_kwargs):
            created_settings.append(settings)
            return fake_server

        monkeypatch.setattr(server_mod, "create_mcp_server", fake_create_mcp_server)

        await server_mod.run_server(
            neo4j_uri="bolt://localhost:7687",
            neo4j_user="neo4j",
            neo4j_password="test-password",
            llm="openai/gpt-4o-mini",
            llm_api_key="sk-test",
            llm_api_base="https://example.invalid/v1",
        )

        assert captured["model"] == "openai/gpt-4o-mini"
        assert captured["kind"] == "llm"
        assert captured["kwargs"] == {
            "api_key": "sk-test",
            "api_base": "https://example.invalid/v1",
        }
        assert len(created_settings) == 1
        assert created_settings[0].kwargs["llm"] is created_provider

    async def test_run_server_rejects_bedrock_llm_api_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.mcp.server as server_mod

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)

        with pytest.raises(
            ValueError, match=r"--llm-api-base is not supported for bedrock/\* providers"
        ):
            await server_mod.run_server(
                neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j",
                neo4j_password="test-password",
                llm="bedrock/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
                llm_api_base="https://example.invalid/v1",
            )

    async def test_run_server_rejects_bedrock_llm_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.mcp.server as server_mod

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)

        with pytest.raises(
            ValueError, match=r"--llm-api-key is not supported for bedrock/\* providers"
        ):
            await server_mod.run_server(
                neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j",
                neo4j_password="test-password",
                llm="bedrock/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
                llm_api_key="test-key",
            )

    async def test_run_server_uses_nams_env_fallbacks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.mcp.server as server_mod

        fake_server = MagicMock()
        fake_server.run_async = AsyncMock()
        created_settings: list[object] = []

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNamsConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setenv("MEMORY_API_KEY", "nams_from_env")
        monkeypatch.setenv("MEMORY_ENDPOINT", "https://memory.example.test/v1")
        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(nam, "NamsConfig", _FakeNamsConfig)

        def fake_create_mcp_server(settings, *_args, **_kwargs):
            created_settings.append(settings)
            return fake_server

        monkeypatch.setattr(server_mod, "create_mcp_server", fake_create_mcp_server)

        await server_mod.run_server(
            neo4j_uri="bolt://localhost:7687",
            neo4j_user="neo4j",
            neo4j_password="test-password",
            backend="nams",
        )

        assert len(created_settings) == 1
        nams_config = created_settings[0].kwargs["nams"]
        assert nams_config.kwargs["endpoint"] == "https://memory.example.test/v1"
        assert nams_config.kwargs["api_key"].get_secret_value() == "nams_from_env"


class TestTransportNormalization:
    """Tests for FastMCP 4 transport resolution (Streamable HTTP vs legacy SSE)."""

    def test_stdio_passes_through(self):
        from neo4j_agent_memory.mcp.server import normalize_transport

        assert normalize_transport("stdio") == "stdio"

    def test_http_passes_through(self):
        from neo4j_agent_memory.mcp.server import normalize_transport

        assert normalize_transport("http") == "http"

    def test_streamable_http_is_a_synonym_for_http(self):
        from neo4j_agent_memory.mcp.server import normalize_transport

        assert normalize_transport("streamable-http") == "http"

    def test_sse_maps_to_http_with_a_warning(self, caplog):
        """`sse` is accepted for compatibility but serves Streamable HTTP."""
        import logging

        from neo4j_agent_memory.mcp.server import normalize_transport

        with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.mcp.server"):
            assert normalize_transport("sse") == "http"
        assert any("deprecated" in record.message for record in caplog.records)

    def test_unknown_transport_raises(self):
        from neo4j_agent_memory.mcp.server import normalize_transport

        with pytest.raises(ValueError, match="Unknown transport"):
            normalize_transport("websocket")

    def test_transports_constant_lists_accepted_names(self):
        from neo4j_agent_memory.mcp.server import TRANSPORTS

        assert set(TRANSPORTS) == {"stdio", "http", "streamable-http", "sse"}


class TestRunServerTransportDispatch:
    """run_server() must hand FastMCP only the transports FastMCP 4 serves."""

    @pytest.mark.parametrize(
        ("requested", "expected"),
        [
            ("stdio", "stdio"),
            ("http", "http"),
            ("streamable-http", "http"),
            ("sse", "http"),
        ],
    )
    async def test_transport_is_normalized_before_run_async(
        self, monkeypatch: pytest.MonkeyPatch, requested: str, expected: str
    ) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.mcp.server as server_mod

        fake_server = MagicMock()
        fake_server.run_async = AsyncMock()
        fake_server.run_http = AsyncMock()

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)
        monkeypatch.setattr(
            server_mod, "create_mcp_server", lambda _settings, *_a, **_k: fake_server
        )

        await server_mod.run_server(
            neo4j_uri="bolt://localhost:7687",
            neo4j_user="neo4j",
            neo4j_password="test-password",
            transport=requested,
            host="127.0.0.1",
            port=8123,
        )

        if expected == "http":
            kwargs = fake_server.run_http.await_args.kwargs
            assert kwargs["host"] == "127.0.0.1"
            assert kwargs["port"] == 8123
        else:
            kwargs = fake_server.run_async.await_args.kwargs
            assert kwargs["transport"] == expected
            # The host owns stderr on stdio; FastMCP's banner is noise there.
            assert kwargs["show_banner"] is False

    async def test_unknown_transport_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.mcp.server as server_mod

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)
        monkeypatch.setattr(
            server_mod, "create_mcp_server", lambda _settings, *_a, **_k: MagicMock()
        )

        with pytest.raises(ValueError, match="Unknown transport"):
            await server_mod.run_server(
                neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j",
                neo4j_password="test-password",
                transport="websocket",
            )


class TestRunServerHttpOptions:
    """HTTP-only options are forwarded without affecting stdio."""

    async def test_forwards_cors_and_stateless_options(self, monkeypatch):
        import neo4j_agent_memory as nam
        import neo4j_agent_memory.config.settings as settings_mod
        import neo4j_agent_memory.mcp.server as server_mod

        fake_server = MagicMock()
        fake_server.run_http = AsyncMock()

        class _FakeSettings:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class _FakeNeo4jConfig:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        monkeypatch.setattr(nam, "MemorySettings", _FakeSettings)
        monkeypatch.setattr(settings_mod, "Neo4jConfig", _FakeNeo4jConfig)
        monkeypatch.setattr(
            server_mod, "create_mcp_server", lambda _settings, *_a, **_k: fake_server
        )

        await server_mod.run_server(
            neo4j_uri="bolt://localhost:7687",
            neo4j_user="neo4j",
            neo4j_password="test-password",
            transport="http",
            allow_origins=["https://app.example.com"],
            stateless_http=True,
        )

        assert fake_server.run_http.await_args.kwargs == {
            "host": "127.0.0.1",
            "port": 8080,
            "allow_origins": ["https://app.example.com"],
            "stateless_http": True,
        }

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"allow_origins": ["https://app.example.com"]},
            {"stateless_http": True},
        ],
    )
    async def test_rejects_http_options_on_stdio(self, kwargs):
        import neo4j_agent_memory.mcp.server as server_mod

        with pytest.raises(ValueError, match="require an HTTP transport"):
            await server_mod.run_server(
                neo4j_uri="bolt://localhost:7687",
                neo4j_user="neo4j",
                neo4j_password="test-password",
                transport="stdio",
                **kwargs,
            )


class TestPreconnectedServerTransports:
    """Neo4jMemoryMCPServer exposes run/run_http with run_sse as a shim."""

    @pytest.fixture
    def server(self):
        from neo4j_agent_memory.mcp.server import Neo4jMemoryMCPServer

        mock_client = MagicMock()
        mock_client._settings.backend = "bolt"
        return Neo4jMemoryMCPServer(mock_client)

    async def test_run_uses_stdio_without_a_banner(self, server):
        server._mcp.run_async = AsyncMock()
        await server.run()
        assert server._mcp.run_async.await_args.kwargs == {
            "transport": "stdio",
            "show_banner": False,
        }

    async def test_run_uses_watchdog_with_configured_interval(self, server, monkeypatch):
        from neo4j_agent_memory.mcp import _lifecycle

        captured = {}

        async def fake_watchdog(coro, *, poll_interval):
            captured["poll_interval"] = poll_interval
            await coro

        monkeypatch.setattr(_lifecycle, "run_with_watchdog", fake_watchdog)
        server._mcp.run_async = AsyncMock()
        await server.run(parent_death_poll_interval=1.5)
        assert captured["poll_interval"] == 1.5
        assert server._mcp.run_async.await_count == 1

    async def test_run_can_disable_watchdog(self, server, monkeypatch):
        from neo4j_agent_memory.mcp import _lifecycle

        watchdog = AsyncMock()
        monkeypatch.setattr(_lifecycle, "run_with_watchdog", watchdog)
        server._mcp.run_async = AsyncMock()
        await server.run(parent_death_check=False)
        watchdog.assert_not_called()
        assert server._mcp.run_async.await_count == 1

    async def test_run_http_uses_streamable_http(self, server):
        server._mcp.run_async = AsyncMock()
        await server.run_http(host="0.0.0.0", port=9000)
        assert server._mcp.run_async.await_args.kwargs == {
            "transport": "http",
            "host": "0.0.0.0",
            "port": 9000,
        }

    async def test_run_http_forwards_cors_and_stateless_options(self, server):
        server._mcp.run_async = AsyncMock()
        await server.run_http(
            allow_origins=["https://app.example.com"],
            stateless_http=True,
        )
        kwargs = server._mcp.run_async.await_args.kwargs
        assert kwargs["allowed_origins"] == ["https://app.example.com"]
        assert kwargs["stateless_http"] is True
        assert len(kwargs["middleware"]) == 1

    async def test_run_http_wildcard_warns_as_development_only(self, server, caplog):
        import logging

        server._mcp.run_async = AsyncMock()
        with caplog.at_level(logging.WARNING, logger="neo4j_agent_memory.mcp.server"):
            await server.run_http(allow_origins=["*"])
        assert "development" in caplog.text

    async def test_run_sse_serves_streamable_http(self, server):
        server._mcp.run_async = AsyncMock()
        await server.run_sse(port=9001)
        assert server._mcp.run_async.await_args.kwargs["transport"] == "http"
        assert server._mcp.run_async.await_args.kwargs["port"] == 9001

    async def test_run_sse_forwards_http_options(self, server):
        server._mcp.run_async = AsyncMock()
        await server.run_sse(
            allow_origins=["https://app.example.com"],
            stateless_http=True,
        )
        kwargs = server._mcp.run_async.await_args.kwargs
        assert kwargs["allowed_origins"] == ["https://app.example.com"]
        assert kwargs["stateless_http"] is True


class TestArgparseLifecycleOptions:
    """The standalone MCP entry point validates and forwards watchdog options."""

    def test_forwards_parent_death_options(self, monkeypatch):
        import sys

        import neo4j_agent_memory.mcp.server as server_mod

        run_server = AsyncMock()
        monkeypatch.setattr(server_mod, "run_server", run_server)
        monkeypatch.setattr(server_mod.asyncio, "run", lambda coro: coro.close())
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mcp-server",
                "--no-parent-death-check",
                "--parent-death-poll-interval",
                "1.5",
            ],
        )
        server_mod.main()
        assert run_server.call_args.kwargs["parent_death_check"] is False
        assert run_server.call_args.kwargs["parent_death_poll_interval"] == 1.5

    def test_forwards_http_browser_options(self, monkeypatch):
        import sys

        import neo4j_agent_memory.mcp.server as server_mod

        run_server = AsyncMock()
        monkeypatch.setattr(server_mod, "run_server", run_server)
        monkeypatch.setattr(server_mod.asyncio, "run", lambda coro: coro.close())
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mcp-server",
                "--transport",
                "http",
                "--allow-origin",
                "https://app.example.com",
                "--stateless",
            ],
        )
        server_mod.main()
        assert run_server.call_args.kwargs["allow_origins"] == ["https://app.example.com"]
        assert run_server.call_args.kwargs["stateless_http"] is True

    @pytest.mark.parametrize("interval", ["0", "-1", "nan", "inf"])
    def test_rejects_invalid_parent_death_interval(self, monkeypatch, interval):
        import sys

        import neo4j_agent_memory.mcp.server as server_mod

        monkeypatch.setattr(
            sys,
            "argv",
            ["mcp-server", "--parent-death-poll-interval", interval],
        )
        with pytest.raises(SystemExit):
            server_mod.main()


class TestCorsHttpBehavior:
    """Exercise CORS through FastMCP's actual ASGI application."""

    async def test_preflight_uses_the_explicit_allowlist(self):
        import httpx
        from fastmcp import FastMCP

        from neo4j_agent_memory.mcp.server import _build_cors_middleware

        allowed = "https://app.example.com"
        app = FastMCP("cors-test").http_app(
            path="/mcp",
            transport="http",
            middleware=_build_cors_middleware([allowed]),
            allowed_origins=[allowed],
        )
        from starlette.responses import JSONResponse

        async def health(_request):
            return JSONResponse({"ok": True})

        app.add_route("/health", health)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.options(
                "/mcp",
                headers={
                    "Origin": allowed,
                    "Access-Control-Request-Method": "POST",
                },
            )
            actual = await client.get("/health", headers={"Origin": allowed})
            rejected = await client.options(
                "/mcp",
                headers={
                    "Origin": "https://untrusted.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == allowed
        # Expose headers belong to the actual response, not the preflight.
        assert "mcp-session-id" in actual.headers["access-control-expose-headers"].lower()
        assert rejected.status_code in (400, 403)
        assert "access-control-allow-origin" not in rejected.headers

    def test_cors_is_disabled_without_an_allowlist(self):
        from neo4j_agent_memory.mcp.server import _build_cors_middleware

        assert _build_cors_middleware(None) == []
        assert _build_cors_middleware([]) == []
