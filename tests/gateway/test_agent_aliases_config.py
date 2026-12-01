"""GatewayConfig agent_aliases round-trip tests (phase 2, t_4aacbaac)."""

from __future__ import annotations

from gateway.config import GatewayConfig, load_gateway_config


def test_agent_aliases_default_empty():
    cfg = GatewayConfig()
    assert cfg.agent_aliases == {}


def test_agent_aliases_round_trip():
    cfg = GatewayConfig(agent_aliases={"custom_bot": "neo"})
    data = cfg.to_dict()
    assert data["agent_aliases"] == {"custom_bot": "neo"}
    rebuilt = GatewayConfig.from_dict(data)
    assert rebuilt.agent_aliases == {"custom_bot": "neo"}


def test_agent_aliases_from_top_level_config():
    cfg = GatewayConfig.from_dict({"agent_aliases": {"custom_bot": "neo"}})
    assert cfg.agent_aliases == {"custom_bot": "neo"}


def test_agent_aliases_nested_gateway_section():
    cfg = GatewayConfig.from_dict({"gateway": {"agent_aliases": {"a": "b"}}})
    assert cfg.agent_aliases == {"a": "b"}


def test_agent_aliases_non_dict_ignored():
    cfg = GatewayConfig.from_dict({"agent_aliases": "oops"})
    assert cfg.agent_aliases == {}


def test_load_gateway_config_has_attribute():
    cfg = load_gateway_config()
    assert isinstance(cfg.agent_aliases, dict)
