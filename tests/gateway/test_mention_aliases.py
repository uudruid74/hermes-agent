"""Unit tests for gateway/mention_aliases.py — the alias registry.

Red-green per task step 1: round-trip translation, unknown handles and
unregistered words pass through untouched, config-driven overrides, and
profile validation at load time.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from gateway.mention_aliases import AliasRegistry, _BUILTIN_ALIASES


@pytest.fixture
def registry():
    """Registry with a known, deterministic handle set (no real config)."""
    return AliasRegistry(
        handle_to_profile={
            "clearview_hermes_bot": "gopher",
            "wintermutedaxbot": "wintermute",
            "zephyrdaxbot": "zephyr",
            "neodaxbot": "neo",
        },
        profiles=frozenset({"gopher", "wintermute", "zephyr", "neo", "ornith"}),
    )


class TestConstructionAndNormalization:
    def test_handles_normalized_case_insensitive(self):
        reg = AliasRegistry(
            handle_to_profile={"@ClearView_Hermes_Bot": "gopher"},
            profiles=frozenset({"gopher"}),
        )
        assert reg.handle_to_profile == {"clearview_hermes_bot": "gopher"}
        assert reg.profile_to_handle == {"gopher": "clearview_hermes_bot"}

    def test_empty_registry_is_safe(self):
        reg = AliasRegistry()
        assert reg.to_canonical("hi") == "hi"
        assert reg.to_platform("hi") == "hi"
        assert reg.mentions("hi") == []

    def test_builtin_defaults_loaded(self):
        with patch(
            "gateway.mention_aliases._profile_names",
            return_value=frozenset({"gopher", "wintermute", "zephyr", "neo"}),
        ):
            reg = AliasRegistry.from_config(config={})
        for handle, prof in _BUILTIN_ALIASES.items():
            assert reg.handle_to_profile.get(handle.lower()) == prof

    def test_builtin_for_uninstalled_profile_dropped(self):
        # Only gopher is installed: every other built-in alias is dropped.
        with patch(
            "gateway.mention_aliases._profile_names",
            return_value=frozenset({"gopher"}),
        ):
            reg = AliasRegistry.from_config(config={})
        assert reg.handle_to_profile == {"clearview_hermes_bot": "gopher"}


class TestToCanonical:
    def test_handle_to_profile(self, registry):
        # The '@' survives: a mention stays a mention, its NAME becomes local.
        assert (
            registry.to_canonical("Hi @Clearview_hermes_bot!")
            == "Hi @gopher!"
        )

    def test_handle_without_at(self, registry):
        assert registry.to_canonical("clearview_hermes_bot said hi") == "gopher said hi"

    def test_case_insensitive_handle(self, registry):
        assert registry.to_canonical("@CLEARVIEW_HERMES_BOT") == "@gopher"

    def test_word_boundaries_respected(self, registry):
        # '_' is a word char: a handle glued to other word chars is NOT a mention.
        text = "clearview_hermes_bot_extra is not a mention"
        assert registry.to_canonical(text) == text
        assert registry.to_canonical("xclearview_hermes_bot") == "xclearview_hermes_bot"

    def test_unknown_handle_passes_through(self, registry):
        assert registry.to_canonical("@not_a_real_bot") == "@not_a_real_bot"

    def test_unregistered_words_passes_through(self, registry):
        text = "plain prose with no mentions anywhere"
        assert registry.to_canonical(text) == text

    def test_multiple_handles_in_one_message(self, registry):
        # '@' is preserved: translation is mention → mention (Evan 2026-12-01).
        assert (
            registry.to_canonical("@neodaxbot and @zephyrdaxbot and @wintermutedaxbot")
            == "@neo and @zephyr and @wintermute"
        )

    def test_profile_mention_at_sign_normalized(self, registry):
        # '@' marks a mention and is preserved; the NAME inside becomes local.
        # A mention requires the '@' (Evan 2026-12-01).
        assert registry.to_canonical("@Gopher") == "@gopher"
        assert registry.to_canonical("@gopher is on it") == "@gopher is on it"
        assert registry.mentions("@Gopher") == ["gopher"]
        # Bare names are naming, not mentioning.
        assert registry.mentions("gopher is on it") == []

    def test_no_cross_contamination_between_handles(self, registry):
        # 'neodaxbot' must not partially rewrite inside 'neodaxbot' itself when
        # another handle shares a prefix; each replace is whole-word exact.
        assert registry.to_canonical("@neodaxbot") == "@neo"


class TestToPlatform:
    def test_profile_to_handle(self, registry):
        # Only '@'-mentions translate to handles. Bare names stay bare:
        # naming is not mentioning (Evan 2026-12-01).
        assert registry.to_platform("Gopher is here") == "Gopher is here"
        assert registry.to_platform("@Gopher is here") == "@clearview_hermes_bot is here"

    def test_lowercase_profile(self, registry):
        assert registry.to_platform("gopher") == "gopher"
        assert registry.to_platform("@gopher") == "@clearview_hermes_bot"

    def test_word_boundaries(self, registry):
        assert registry.to_platform("@neo") == "@neodaxbot"
        assert registry.to_platform("@neon") == "@neon"
        assert registry.to_platform("@gopher's") == "@clearview_hermes_bot's"
        assert registry.to_platform("neo") == "neo"

    def test_unregistered_profile_name_passes(self, registry):
        # ornith has no handle in this registry — must pass untouched.
        assert registry.to_platform("ornith") == "ornith"

    def test_round_trip(self, registry):
        for text in (
            "@Clearview_hermes_bot and @neodaxbot",
            "hello gopher, it's wintermute",
            "no mentions",
        ):
            canonical = registry.to_canonical(text)
            wire = registry.to_platform(canonical)
            assert registry.to_canonical(wire) == canonical


class TestMentions:
    def test_detects_handle_and_name_forms(self, registry):
        # A mention requires '@'. The bare name in the same sentence is
        # naming, not mentioning, and must NOT fire a wake.
        assert registry.mentions("@zephyrdaxbot and gopher") == ["zephyr"]
        assert registry.mentions("@zephyrdaxbot and @gopher") == ["zephyr", "gopher"]

    def test_deduplicated_first_mention_order(self, registry):
        assert registry.mentions("gopher, Gopher, @clearview_hermes_bot") == ["gopher"]
        assert registry.mentions("@gopher, @Gopher, @clearview_hermes_bot") == ["gopher"]

    def test_no_mentions(self, registry):
        assert registry.mentions("nobody here") == []


class TestConfigAndValidation:
    def test_config_overrides_builtin(self):
        with patch("gateway.mention_aliases._profile_names", return_value=frozenset({"gopher"})):
            reg = AliasRegistry.from_config(
                config={"clearview_hermes_bot": "gopher"}
            )
        assert reg.handle_to_profile["clearview_hermes_bot"] == "gopher"

    def test_invalid_profile_dropped(self):
        with patch("gateway.mention_aliases._profile_names", return_value=frozenset({"gopher"})):
            reg = AliasRegistry.from_config(
                config={"mystery_bot": "nobody"}
            )
        assert "mystery_bot" not in reg.handle_to_profile

    def test_from_gateway_config_object(self):
        class FakeConfig:
            agent_aliases = {"custom_bot": "neo"}

        with patch("gateway.mention_aliases._profile_names", return_value=frozenset({"neo"})):
            reg = AliasRegistry.from_config(config=FakeConfig())
        assert reg.handle_to_profile["custom_bot"] == "neo"
