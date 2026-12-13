"""MCP lazy spawn + idle exit, default ON (t_69238ce7).

Contracts (brief ~/.hermes/profiles/neo/outbox/mcp-lazy-spawn-idle-exit-2026-12-13.md):
1. A lazy server (default true) with a current schema-cache entry registers
   DORMANT: tools registered, NO child process spawned, no connect.
2. Lazy + NO cache entry (first boot): server connects once to populate the
   cache — goes down the normal discovery path.
3. A tool call on a dormant server cold-starts it inside the call; failure
   looks like a normal connection error, not a crash.
4. Idle exit maps onto the existing stdio recycle (idle_timeout_seconds);
   config wins, 0 disables, default 600 when lazy.
5. Every successful live connect writes the schema cache entry.
"""
import types

import pytest

import tools.mcp_tool as mt
import tools.mcp_schema_cache as msc


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Isolate module state + cache file per test."""
    monkeypatch.setattr(msc, "_cache_path", lambda: tmp_path / "mcp_cache.json")
    with mt._lock:
        mt._servers.clear()
        mt._server_connecting.clear()
        mt._server_connect_errors.clear()
    yield
    with mt._lock:
        mt._servers.clear()
        mt._server_connecting.clear()
        mt._server_connect_errors.clear()


def _write_cache(server_name: str, config: dict, tools: list) -> None:
    fp = msc.config_fingerprint(config)
    msc.write_cache_entry(server_name, fp, tools=tools, utility_tools=[])


class TestLazyFlags:
    def test_defaults_on(self):
        lazy, idle, cold = mt._get_lazy_flags({})
        assert lazy is True
        assert idle == 600.0
        assert cold == 15.0

    def test_explicit_overrides(self):
        lazy, idle, cold = mt._get_lazy_flags(
            {"lazy": False, "idle_exit_seconds": 0, "cold_start_timeout": 60}
        )
        assert lazy is False
        assert idle == 0.0  # 0 = disabled, preserved
        assert cold == 60.0

    def test_lazy_false_means_no_idle_default(self):
        lazy, idle, cold = mt._get_lazy_flags({"lazy": False})
        assert lazy is False
        assert idle is None

    def test_garbage_values_fall_back(self):
        lazy, idle, cold = mt._get_lazy_flags(
            {"idle_exit_seconds": "banana", "cold_start_timeout": -5}
        )
        assert idle is None
        assert cold == 15.0


class TestDormantRegistration:
    def test_dormant_registers_from_cache_without_spawn(self, isolated, monkeypatch):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "tool one",
             "inputSchema": {"type": "object", "properties": {}}},
        ])
        spawned = []

        def _no_spawn(name, cfg):
            spawned.append(name)
            raise AssertionError("dormant registration must not spawn")

        monkeypatch.setattr(mt, "_connect_server", _no_spawn)
        registered = mt._register_dormant_server("srv", config)
        assert registered, "cache-present lazy server must register tools"
        assert all(n.startswith("mcp__srv__") for n in registered)
        assert spawned == []
        # Dormant marker + no run task + no session
        with mt._lock:
            server = mt._servers["srv"]
        assert server._lazy_dormant is True
        assert server._task is None
        assert server.session is None
        # Tools are registered in the registry
        from tools.registry import registry
        for n in registered:
            assert registry.get_entry(n) is not None

    def test_cache_miss_returns_empty_no_spawn(self, isolated, monkeypatch):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        monkeypatch.setattr(
            mt, "_connect_server",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no spawn")),
        )
        assert mt._register_dormant_server("srv", config) == []
        with mt._lock:
            assert "srv" not in mt._servers

    def test_fingerprint_change_invalidates_dormancy(self, isolated):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        changed = {"command": "npx", "args": ["-y", "fake-server", "--flag"]}
        assert mt._register_dormant_server("srv", changed) == []


class TestRegisterServersRouting:
    def test_lazy_with_cache_is_dormant_after_register_mcp_servers(
        self, isolated, monkeypatch
    ):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(
            mt, "_connect_server",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no spawn")),
        )
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        names = mt.register_mcp_servers({"srv": config})
        assert names, "tools must be registered dormant"
        with mt._lock:
            server = mt._servers["srv"]
        assert server._lazy_dormant is True

    def test_idle_exit_injected_into_config_for_recycle(self, isolated, monkeypatch):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(
            mt, "_connect_server",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no spawn")),
        )
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        mt.register_mcp_servers({"srv": config})
        assert config["idle_timeout_seconds"] == 600.0

    def test_explicit_idle_zero_not_overwritten(self, isolated, monkeypatch):
        config = {"command": "npx", "args": ["-y", "fake-server"],
                  "idle_exit_seconds": 0}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(
            mt, "_connect_server",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no spawn")),
        )
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        mt.register_mcp_servers({"srv": config})
        assert config["idle_timeout_seconds"] == 0  # reaping disabled


class TestColdStart:
    def test_call_on_dormant_cold_starts(self, isolated, monkeypatch):
        """A tool call on a dormant server spawns + connects, then proceeds."""
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        mt.register_mcp_servers({"srv": config})

        # Fake the cold start: a live server replaces the dormant one.
        live = mt.MCPServerTask("srv")
        live._config = config
        live.session = types.SimpleNamespace()  # "connected"
        cold_started = []

        def _fake_cold_start(server_name, cfg):
            cold_started.append(server_name)
            with mt._lock:
                mt._servers[server_name] = live
            return live

        monkeypatch.setattr(mt, "_cold_start_sync", _fake_cold_start)
        server = mt._get_connected_server_for_call("srv")
        assert cold_started == ["srv"]
        assert server is live

    def test_cold_start_failure_returns_none(self, isolated, monkeypatch):
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        mt.register_mcp_servers({"srv": config})

        monkeypatch.setattr(
            mt, "_cold_start_sync",
            lambda name, cfg: None,  # cold start failed
        )
        assert mt._get_connected_server_for_call("srv") is None

    def test_concurrent_cold_start_does_not_duplicate(self, isolated, monkeypatch):
        """Two racing calls: the second sees _server_connecting and bails."""
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        _write_cache("srv", config, [
            {"name": "t1", "description": "d", "inputSchema": {"type": "object"}},
        ])
        monkeypatch.setattr(mt, "_filter_suspicious_mcp_servers",
                            lambda s: dict(s))
        monkeypatch.setattr(mt, "_ensure_mcp_loop", lambda: None)
        mt.register_mcp_servers({"srv": config})

        with mt._lock:
            mt._server_connecting.add("srv")  # simulate an in-flight cold start
        assert mt._get_connected_server_for_call("srv") is None


class TestCacheWriteOnConnect:
    def test_live_connect_writes_cache(self, isolated, monkeypatch):
        """_discover_tools persists the manifest after every live connect."""
        import asyncio

        server = mt.MCPServerTask("srv")
        server._config = {"command": "npx", "args": ["-y", "fake-server"]}
        async def _fake_list_tools(**kwargs):
            class _R:
                tools = [fake_tool]
            return _R()

        fake_tool = types.SimpleNamespace(
            name="t1", description="tool one",
            inputSchema={"type": "object", "properties": {}},
        )
        server.session = types.SimpleNamespace(list_tools=_fake_list_tools)
        server._ready.set()

        written = {}
        monkeypatch.setattr(
            mt, "_write_schema_cache_for_server",
            lambda s: written.setdefault("srv", [t.name for t in s._tools]),
        )

        async def _paginate(list_method, attr, name):
            return [fake_tool]

        monkeypatch.setattr(mt, "_paginate_full_list", _paginate)
        asyncio.run(server._discover_tools())
        assert written.get("srv") == ["t1"]


class TestDormantSessionSurface:
    """Regression for t_a8e67cda: dormant-from-cache tools must reach the
    SESSION tool surface, not just the process registry.

    Proven in prod on 2992d27522: registry had the tool, but
    get_tool_definitions excluded it because registry.get_definitions
    drops every tool whose check_fn() is False — and the MCP check_fn
    returned False for a dormant server (no session, no recycle reason).
    The existing tests stayed green because they asserted
    registry.get_all_tool_names() only.
    """

    def _register_dormant(self, config):
        _write_cache("srv", config, [
            {"name": "t1", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}},
        ])
        registered = mt._register_dormant_server("srv", config)
        assert registered, "cache-present lazy server must register tools"
        return registered

    def test_dormant_check_fn_is_true(self, isolated):
        """The predicate root cause: a dormant server's availability check
        must report invocable (first call cold-starts it)."""
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        registered = self._register_dormant(config)
        check = mt._make_check_fn("srv")
        assert check() is True

    def test_dormant_tool_in_session_surface(self, isolated):
        """The session surface (get_tool_definitions, the exact call the
        tool_search bridge scopes to) must include dormant MCP tools."""
        from model_tools import get_tool_definitions
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        registered = self._register_dormant(config)
        defs = get_tool_definitions(
            enabled_toolsets=["mcp-srv"],
            quiet_mode=True, skip_tool_search_assembly=True,
        )
        names = {d["function"]["name"] for d in defs}
        assert set(registered) <= names

    def test_scoped_bridge_catalog_includes_dormant(self, isolated):
        """tool_search's scoped deferrable catalog — the gate that rejected
        the prod tool_call with 'not available in this session' — must
        include dormant tools."""
        from tools import tool_search as ts
        from model_tools import get_tool_definitions
        config = {"command": "npx", "args": ["-y", "fake-server"]}
        registered = self._register_dormant(config)
        defs = get_tool_definitions(
            enabled_toolsets=["mcp-srv"],
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or []
        scoped = ts.scoped_deferrable_names(defs)
        assert set(registered) <= scoped

    def test_all_servers_dormant_reach_session(self, isolated):
        """The real next-restart scenario: EVERY server dormant from cache
        at boot — all their tools must reach the session surface."""
        from model_tools import get_tool_definitions
        cfg_a = {"command": "npx", "args": ["-y", "fake-a"]}
        cfg_b = {"command": "npx", "args": ["-y", "fake-b"]}
        _write_cache("srva", cfg_a, [
            {"name": "ta", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}},
        ])
        _write_cache("srvb", cfg_b, [
            {"name": "tb", "description": "d",
             "inputSchema": {"type": "object", "properties": {}}},
        ])
        reg_a = mt._register_dormant_server("srva", cfg_a)
        reg_b = mt._register_dormant_server("srvb", cfg_b)
        assert reg_a and reg_b
        defs = get_tool_definitions(
            enabled_toolsets=["mcp-srva", "mcp-srvb"],
            quiet_mode=True, skip_tool_search_assembly=True,
        )
        names = {d["function"]["name"] for d in defs}
        assert set(reg_a) | set(reg_b) <= names

    def test_unconnected_server_still_unavailable(self, isolated):
        """A server that was never registered (not even dormant) must stay
        unavailable — the fix does not open the check for everything."""
        check = mt._make_check_fn("ghost")
        assert check() is False
