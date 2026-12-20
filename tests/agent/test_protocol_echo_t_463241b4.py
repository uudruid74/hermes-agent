"""t_463241b4 — protocol-envelope echo turns must never be delivered as chat.

Ornith 377080: assistant text-only turn whose whole body is the OOB-steer
marker wrapped around the tell-envelope note it had just read — re-wrapped
from the STEER_CHANNEL_NOTE sample in its own system prompt. Delivered to
Telegram as a chat message; nothing was steered. Earlier 368782 shows the
same mirror reflex (marker + `<STOP>` directive echoed as a reply).

The gate: `is_protocol_echo_turn` flags text-only assistant turns that
BEGIN with protocol furniture (OOB marker + recited tell envelope, or a
bare tell-envelope regurgitation). Real replies that quote the marker
mid-body after their own prose (368782's second half) must keep flowing.
"""

from agent.internal_compression_fallback import is_protocol_echo_turn


_OOB_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user, "
    "delivered mid-turn; not tool output]"
)
_OOB_CLOSE = "[/OUT-OF-BAND USER MESSAGE]"
_TELL_TAIL = (
    "If a reply is required, use 'tell' with agent='gopher' and "
    "session_id='20261129_044609_042dea68' — that routes the reply into "
    "this exact session."
)


def _assistant(content, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return msg


def test_oob_marker_wrapped_tell_note_is_flagged():
    # The exact 377080 shape: marker + <gopher>-wrapped takeover note +
    # tell-envelope tail. Pure recitation, no prose of the model's own.
    content = (
        f"{_OOB_OPEN}\n"
        "<gopher>\n\n"
        "[gopher — takeover note, t_325c2300]\n\n"
        "zephyr is out for good. Evan has handed his jobs to me.\n"
        "</gopher>\n\n"
        f"{_TELL_TAIL}"
    )
    assert is_protocol_echo_turn(_assistant(content))


def test_bare_tell_envelope_regurgitation_is_flagged():
    content = (
        "[ornith] Incoming message from gopher follows:\n"
        "---\n"
        "[gopher — takeover note, t_325c2300]\n"
        "...body...\n"
        "---\n"
        f"{_TELL_TAIL}"
    )
    assert is_protocol_echo_turn(_assistant(content))


def test_marker_quote_with_real_reply_prose_is_not_flagged():
    # The 368782 shape: marker block quoted, then the model's own report.
    # Delivered useful content — must keep flowing.
    content = (
        f"{_OOB_OPEN}\n"
        "<STOP> — do not retry the oversized session. If fresh continuation "
        "is unavailable, report that blocker.</OUT-OF-BAND USER MESSAGE>\n\n"
        "The user wants me to stop retrying the oversized session. Let me "
        "report the blocker to the reviewer. The compression ran 3 times "
        "and each pass left the request over the provider window; here is "
        "the telemetry."
    )
    assert not is_protocol_echo_turn(_assistant(content))


def test_tool_call_turn_is_never_flagged():
    content = f"{_OOB_OPEN}\n<gopher>\nnote\n</gopher>\n{_TELL_TAIL}"
    tool_calls = [{"id": "c1", "type": "function", "function": {"name": "tell", "arguments": "{}"}}]
    assert not is_protocol_echo_turn(_assistant(content, tool_calls=tool_calls))


def test_normal_reply_is_not_flagged():
    assert not is_protocol_echo_turn(_assistant("Step 5 re-submitted; report matches source now."))


def test_user_or_tool_role_never_flagged():
    assert not is_protocol_echo_turn({"role": "user", "content": f"{_OOB_OPEN}\n{_TELL_TAIL}"})
    assert not is_protocol_echo_turn({"role": "tool", "content": f"{_OOB_OPEN}\n{_TELL_TAIL}"})


def test_empty_and_nonstring_content_safe():
    assert not is_protocol_echo_turn(_assistant(""))
    assert not is_protocol_echo_turn(_assistant(None))
    assert not is_protocol_echo_turn({"role": "assistant", "content": 12345})
