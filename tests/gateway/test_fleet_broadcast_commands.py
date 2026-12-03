"""Fleet broadcast commands — /compress-all fan-out (Evan 2026-12-01).

One shared-chat command that EVERY bot processes, independent of mention
gating, so a single message compresses every agent's own session in the
topic at once. Each gateway still only touches its own profile's session;
the "all" is achieved by broadcast, never by cross-profile access.

Covers:
- mention-gate exemption recognizes /compress-all, the @bot-suffixed form,
  and the registry aliases (compact-all, compressall)
- the exemption is mention-gating ONLY: the allowed_chats whitelist stays a
  hard gate, plain text never matches, non-fleet slash commands are exempted
  nothing
- the dispatcher routes canonical compress-all to the fleet handler
"""

from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig


def _make_adapter(*, allowed_chats=None, require_mention=True):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    extra = {"require_mention": require_mention}
    if allowed_chats is not None:
        extra["allowed_chats"] = allowed_chats

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(enabled=True, token="***", extra=extra)
    adapter._bot = SimpleNamespace(id=999, username="hermes_bot")
    # mention-pattern regexes compiled like the live adapter does
    adapter._mention_patterns = adapter._compile_mention_patterns()
    # Authorization is exercised via the handler, not the gate — stub the
    # callback-auth path like the other gate tests do.
    adapter._is_callback_user_authorized = lambda *_a, **_kw: True
    return adapter


def _group_msg(text, chat_id=-100):
    return SimpleNamespace(
        text=text,
        caption=None,
        entities=[],
        caption_entities=[],
        message_thread_id=6,
        chat=SimpleNamespace(id=chat_id, type="supergroup"),
        from_user=SimpleNamespace(id=8900123006),
        reply_to_message=None,
    )


class TestFleetBroadcastRecognition:
    def test_compress_all_recognized(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/compress-all")) is True

    def test_bot_suffixed_form_recognized(self):
        adapter = _make_adapter()
        msg = _group_msg("/compress-all@ZephyrDaxBot")
        assert adapter._is_fleet_broadcast_command(msg) is True

    def test_registry_alias_recognized(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/compact-all")) is True
        assert adapter._is_fleet_broadcast_command(_group_msg("/compressall")) is True

    def test_plain_text_never_matches(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("compress-all please")) is False
        assert adapter._is_fleet_broadcast_command(_group_msg("/compress everything")) is False

    def test_other_commands_not_exempt(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/stop")) is False
        assert adapter._is_fleet_broadcast_command(_group_msg("/compress")) is False


class TestFleetBroadcastGate:
    def test_gate_passes_without_mention(self):
        """The whole point: require_mention=True, no @mention anywhere, the
        broadcast command still processes."""
        adapter = _make_adapter(require_mention=True)
        assert adapter._should_process_message(_group_msg("/compress-all"), is_command=True) is True

    def test_gate_ignores_broadcast_as_text(self):
        """Same words arriving as a TEXT update (not a command) are NOT
        exempted — the exemption is is_command-only, so a quoted or chatty
        '/compress-all' in prose never fans out."""
        adapter = _make_adapter(require_mention=True)
        assert adapter._should_process_message(_group_msg("/compress-all"), is_command=False) is False

    def test_allowed_chats_whitelist_still_hard_gate(self):
        """Broadcast exemption must NOT bypass the chat whitelist — a
        broadcast from a non-allowlisted chat is ignored like everything
        else."""
        adapter = _make_adapter(allowed_chats=["-200"], require_mention=True)
        assert adapter._should_process_message(_group_msg("/compress-all", chat_id=-999),
                                               is_command=True) is False

    def test_broadcast_passes_in_allowlisted_chat(self):
        adapter = _make_adapter(allowed_chats=["-100"], require_mention=True)
        assert adapter._should_process_message(_group_msg("/compress-all"), is_command=True) is True

    def test_normal_command_still_needs_mention(self):
        """The exemption does not leak to ordinary slash commands."""
        adapter = _make_adapter(require_mention=True)
        assert adapter._should_process_message(_group_msg("/compress"), is_command=True) is False


class TestFleetBroadcastDispatch:
    def test_canonical_routes_to_fleet_handler(self):
        from hermes_cli.commands import resolve_command
        cmd = resolve_command("compress-all")
        assert cmd is not None
        assert cmd.name == "compress-all"
        assert cmd.gateway_only is True
        # aliases resolve to the same canonical command
        assert resolve_command("compact-all").name == "compress-all"
        assert resolve_command("compressall").name == "compress-all"


    def test_handler_exists_and_prefixes_profile(self, monkeypatch):
        from gateway.slash_commands import GatewaySlashCommandsMixin

        monkeypatch.setenv("HERMES_PROFILE", "zephyr")
        mixin = object.__new__(GatewaySlashCommandsMixin)

        async def fake_compress(event):
            return "context compressed"

        mixin._handle_compress_command = fake_compress
        import asyncio

        result = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
            mixin._handle_compress_all_command(None)
        )
        assert result == "[zephyr] context compressed"


# ---------------------------------------------------------------------------
# /new-all — the reset counterpart (Evan 2026-12-03)
# ---------------------------------------------------------------------------


class TestNewAllRecognition:
    def test_new_all_recognized(self):
        from plugins.platforms.telegram.adapter import TelegramAdapter

        assert "new-all" in TelegramAdapter.FLEET_BROADCAST_COMMANDS
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/new-all")) is True

    def test_bot_suffixed_form_recognized(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/new-all@GopherBot")) is True

    def test_registry_aliases_recognized(self):
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/reset-all")) is True
        assert adapter._is_fleet_broadcast_command(_group_msg("/newall")) is True

    def test_plain_new_is_not_a_broadcast(self):
        """/new stays mention-gated — only the -all form fans out."""
        adapter = _make_adapter()
        assert adapter._is_fleet_broadcast_command(_group_msg("/new")) is False

    def test_gate_passes_without_mention(self):
        adapter = _make_adapter(require_mention=True)
        assert adapter._should_process_message(_group_msg("/new-all"), is_command=True) is True


class TestNewAllDispatch:
    def test_registry_entry(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("new-all")
        assert cmd is not None
        assert cmd.name == "new-all"
        assert cmd.gateway_only is True
        # mid-run the reset must interrupt first, like /new
        assert cmd.busy_policy == "interrupt_then_dispatch"
        assert resolve_command("reset-all").name == "new-all"
        assert resolve_command("newall").name == "new-all"

    def test_handler_resets_and_prefixes_profile(self, monkeypatch):
        import asyncio

        from gateway.slash_commands import GatewaySlashCommandsMixin

        monkeypatch.setenv("HERMES_PROFILE", "gopher")
        monkeypatch.delenv("HERMES_AGENT_NAME", raising=False)
        mixin = object.__new__(GatewaySlashCommandsMixin)

        calls = []

        async def fake_reset(event):
            calls.append(event)
            return "Started a new Hermes session."

        mixin._handle_reset_command = fake_reset

        result = asyncio.new_event_loop().run_until_complete(
            mixin._handle_new_all_command("EVENT")
        )
        assert calls == ["EVENT"]
        assert result == "[gopher] Started a new Hermes session."

    def test_handler_preserves_ephemeral_ttl(self, monkeypatch):
        import asyncio

        from gateway.platforms.base import EphemeralReply
        from gateway.slash_commands import GatewaySlashCommandsMixin

        monkeypatch.setenv("HERMES_PROFILE", "zephyr")
        monkeypatch.delenv("HERMES_AGENT_NAME", raising=False)
        mixin = object.__new__(GatewaySlashCommandsMixin)

        async def fake_reset(event):
            return EphemeralReply("fresh session", ttl_seconds=42)

        mixin._handle_reset_command = fake_reset

        result = asyncio.new_event_loop().run_until_complete(
            mixin._handle_new_all_command(None)
        )
        assert isinstance(result, EphemeralReply)
        assert result == "[zephyr] fresh session"
        assert result.ttl_seconds == 42
