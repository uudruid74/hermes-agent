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
