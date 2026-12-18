"""Canonical synthetic user-row prefixes (t_65211a59).

User-role rows that carry runtime notifications rather than human intent.
They must never anchor the protected tail or count as real user turns.

This leaf module is the SINGLE SOURCE OF TRUTH for those prefixes across
the compression stack: agent/context_compressor.py and
agent/conversation_compression.py both re-export it. It was previously two
drifting copies (a two-entry list here, a five-entry list there) — four
shapes the codebase already declared synthetic were unclassified in the
compressor that owns the tail anchor, which is how a runtime wake-note row
anchored ornith's protected tail and committed 213 consecutive N->N no-op
passes (t_8ec07b41, 2026-12-16).

Class rule: every NEW runtime-injected user-row shape (wake notes, watch
notes, curator notes, continuation notes, skill invocation notes,
compaction payloads) must be added to THIS tuple the day it is introduced —
a miss makes the row a "real human turn" and the tail anchor trusts it.
The table-driven test
tests/agent/test_noop_compression_success_t65211a59.py builds its fixtures
from the real emitter constants, so an emitter rename breaks the test
rather than production.

Keep this module dependency-free (stdlib only): both consumers import it
at module level inside a dense import graph.
"""

NON_HUMAN_USER_PREFIXES = (
    # conversation_loop.py _get_continuation_prompt — stream-recovery notes:
    "[System: Your previous response was truncated",
    "[System: The previous response was cut off",
    "[System: Your previous tool call",
    # gateway/run.py _AUTO_CONTINUE_FALLBACK_PREFIX / _AUTO_CONTINUE_NOTE_PREFIX:
    "[System note: A new message",
    "[System note: Your previous turn",
    # Compaction payload rows re-ingested as user rows (the — INTERNAL
    # FALLBACK wrapper variant is present on the live Ornith transcript):
    "[CONTEXT WINDOW COMPRESSED]",
    "[CONTEXT WINDOW COMPRESSED — INTERNAL FALLBACK]",
    "[PRIOR CONTEXT",
    # Background curator / watch notifications (ornith 2026-12-15 06:55):
    "[BACKGROUND CURATOR — persistent file changes made after your ",
    "[IMPORTANT: Background process ",
    # agent/skill_commands.py _SKILL_INVOCATION_PREFIX:
    "[IMPORTANT: The user has invoked the ",
    # conversation_compression synthetic markers:
    "[Your active task list was preserved across context compression]",
)


# ── Peer-agent wake / plan-review delivery envelopes (2026-12-17) ──────────
# Cross-agent wakes ('hermes send -t', tell) and plan-tool step notices ride
# user-role rows in the recipient's session. They arrive through shared
# multi-user threads, so gateway/run.py sender-prefixes them as
# '[profile] <body>' — the optional tag is TRANSPORT, not authorship, and
# the body is the discriminator.
#
# These rows are continuity state, not human intent: if one is the newest
# user-role row, _ensure_last_user_message_in_tail (#10896) pins the tail
# cut to it — on ornith's live transcript the newest such row sat at idx 2,
# the compressible window collapsed to 3 rows, and every compression pass
# no-opped (session 20261129_231949_b87ce523, 2026-12-17 04:40). The
# compressor was honest; the WINDOW was the casualty. Same failure class as
# the wake-note anchor above, one emitter family later.

import re as _re

_SENDER_TAG_RE = _re.compile(r"^\[[^\]\n]{1,64}\] ")


def strip_sender_tag(text):
    """Remove one leading gateway sender tag ('[profile] ') if present."""
    if isinstance(text, str):
        return _SENDER_TAG_RE.sub("", text, count=1)
    return text


# Envelope BODY prefixes (matched AFTER tag-strip). Source emitters:
WAKE_ENVELOPE_BODY_PREFIXES = (
    # gateway/mention_wake.py:280 — tell/mention wake envelope
    "Incoming message from ",
)
PLAN_NOTICE_BODY_PREFIXES = (
    # tools/plan_binding_adapter.py — worker-facing review notifications
    "Advancement has been denied. Reason: ",
    "Task t_",            # 'Task <id> Step N Approved by ...' / 'auto-approved.'
    "Now complete Step ",
    "Step ",              # 'Step N summary submitted. Pause and wait for '
)
# agent/chat_completion_helpers.py — the turn-loop's max-iterations notice,
# appended to `messages` as a user row when the tool-calling cap is hit.
# Runtime scaffolding (forces a summary response), never human intent.
# On ornith (2026-12-17 18:14) it sat at idx 2 of a 142-row transcript,
# anchored the tail, emptied the window, and 1,094 no-progress passes
# death-looped the session at ~2.2s cadence.
ITERATION_LIMIT_BODY_PREFIXES = (
    "You've reached the maximum number of tool-calling iterations allowed.",
)
ENVELOPE_BODY_PREFIXES = (
    WAKE_ENVELOPE_BODY_PREFIXES
    + PLAN_NOTICE_BODY_PREFIXES
    + ITERATION_LIMIT_BODY_PREFIXES
)


def is_delivery_envelope_user_turn(message):
    """True for user-role rows whose body is a wake/plan delivery envelope.

    Tag-aware: strips one '[profile] ' sender tag before matching, so both
    the tagged and untagged delivery shapes classify. A tagged HUMAN message
    ('[Evan] What happened?') strips to prose that matches no envelope
    prefix and stays real.
    """
    content = message.get("content")
    if not isinstance(content, str):
        return False
    body = strip_sender_tag(content).strip()
    return any(body.startswith(p) for p in ENVELOPE_BODY_PREFIXES)
