#!/usr/bin/env python3
"""Listen state: per-topic Agent-In-Charge listening session.

Phase 2, t_4aacbaac step 6. Tracks listen sessions started by the ``listen``
command (AIC + mentioned agents). Completion rules (Evan H1/H6 rulings):
- a listen completes when EVERY mentioned agent has posted a reply in the
  topic, OR the deadline / quiet-topic timeout expires;
- completion wakes the AIC with a summary (participants + who replied) and
  the "Listen complete." review prompt;
- replies are detected on ``on_processing_complete``: the profile whose
  gateway finished processing a message in the topic counts as replied.

Storage lives in the shared kanban DB (same file as board_state) — table
``listen_state``.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import time
import uuid
from typing import Optional

logger = logging.getLogger(__name__)

LISTEN_TABLE = "listen_state"

_SHARED_CHAT_TYPES = {"group", "supergroup", "channel"}

# Evan: the deadline is the quiet-topic backstop for agents that never reply,
# AND the absolute timeout that must never leave the listener's tool calls
# turned off forever ("we should have an absolute timeout so that the listener
# doesn't have their tool calls turned off forever").
LISTEN_DEADLINE_SECONDS = 900  # 15 minutes

# Completion quiescence (Evan 2026-12-02): "It needs to wait for all agents
# to go silent completely." A reply mark only counts once the agent's
# processing has gone quiet — an agent mid-turn (long tool calls, streamed
# chunks, subagents) can end one message while still working. The all-replied
# finalize waits for a quiet window of this many seconds AFTER the last reply
# mark, and any new activity from an expected agent restarts the window.
LISTEN_QUIET_SECONDS = 30

# Early bump: a mentioned agent that has NOT replied by this fraction of the
# deadline gets one nudge. Fires once per listen per agent. The delay is
# anchored on ``created_at`` (real elapsed time), NOT on ``deadline``: with a
# zero/unknown deadline the old formula produced a bump point in the past and
# nudged within seconds of the listen starting (Evan 2026-12-02: "That listen
# nudge should also be after a few minutes, not 2 seconds").
LISTEN_BUMP_FRACTION = 0.25
# Hard floor: never bump sooner than this many seconds after the listen began,
# whatever the deadline math says.
LISTEN_BUMP_MIN_SECONDS = 180

# Nudge copy: NO instruction to reply by @-mention. Telling an agent to answer
# "by @-mentioning" made every nudged agent reply with a mention, which
# re-fired the mention scanner and produced the mention-reply loop Evan killed
# on 2026-12-02 ("mentions do not tell the agent to reply with another mention
# and those nudges are all wrong"). The agent simply reports status in-topic.
_BUMP_PROMPT = (
    "Listen nudge: you were mentioned in a listen prompt and have not replied "
    "yet. If you have completed work or have a status, post a brief summary in "
    "the topic. If you are still working, say so — the listener will otherwise "
    "move on without you."
)

_LISTEN_COMPLETE_PROMPT = (
    "Listen complete. Review your goals and evaluate responses to minimize "
    "work. If no consensus has been reached, use a new listen prompt."
)


def _platform_value(platform) -> str:
    val = getattr(platform, "value", platform)
    return str(val or "").strip()


def topic_key_for_source(source) -> Optional[str]:
    """Stable topic key for a chat source; None outside shared chats."""
    chat_type = str(getattr(source, "chat_type", "") or "").strip().lower()
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    platform = _platform_value(getattr(source, "platform", None))
    if not chat_id:
        return None
    if chat_type not in _SHARED_CHAT_TYPES and not thread_id:
        return None
    return f"{platform}:{chat_id}:{thread_id}"


def _wake_target(profile: str, source) -> Optional[str]:
    platform = _platform_value(getattr(source, "platform", None))
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    if not platform or not chat_id:
        return None
    target = f"{profile}:{platform}:{chat_id}"
    if thread_id:
        target = f"{target}:{thread_id}"
    return target


class ListenStore:
    """SQLite-backed listen state (kanban consolidated DB)."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            from hermes_cli.kanban_db import kanban_db_path

            db_path = str(kanban_db_path())
        self.db_path = db_path
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {LISTEN_TABLE} (
                        listen_id    TEXT PRIMARY KEY,
                        board_slug   TEXT NOT NULL,
                        topic_key    TEXT NOT NULL,
                        aic          TEXT NOT NULL,
                        expected     TEXT NOT NULL,  -- JSON list of profiles
                        replies      TEXT NOT NULL,  -- JSON dict profile -> 0/1
                        deadline     INTEGER NOT NULL,
                        status       TEXT NOT NULL DEFAULT 'active',
                        created_at   INTEGER NOT NULL,
                        finished_at  INTEGER
                    )
                    """
                )
                # Columns added after the original deployment (bump tracking).
                # ALTER TABLE ... ADD COLUMN is a no-op when the column already
                # exists; the try/except keeps older DBs working.
                for _ddl in (
                    f"ALTER TABLE {LISTEN_TABLE} ADD COLUMN bumped TEXT NOT NULL DEFAULT '[]'",
                    f"ALTER TABLE {LISTEN_TABLE} ADD COLUMN deadline_seconds INTEGER NOT NULL DEFAULT {LISTEN_DEADLINE_SECONDS}",
                    f"ALTER TABLE {LISTEN_TABLE} ADD COLUMN quiet_until INTEGER NOT NULL DEFAULT 0",
                ):
                    try:
                        conn.execute(_ddl)
                    except sqlite3.OperationalError:
                        pass
        finally:
            conn.close()

    def start(
        self,
        *,
        board_slug: str,
        topic_key: str,
        aic: str,
        expected: list[str],
        deadline: int,
        deadline_seconds: int = LISTEN_DEADLINE_SECONDS,
    ) -> str:
        listen_id = uuid.uuid4().hex[:12]
        replies = {p: 0 for p in expected}
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    f"INSERT INTO {LISTEN_TABLE} "
                    "(listen_id, board_slug, topic_key, aic, expected, replies, "
                    " deadline, status, created_at, bumped, deadline_seconds) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        listen_id,
                        board_slug,
                        topic_key,
                        aic,
                        json.dumps(expected),
                        json.dumps(replies),
                        deadline,
                        "active",
                        int(time.time()),
                        "[]",
                        int(deadline_seconds),
                    ),
                )
        finally:
            conn.close()
        return listen_id

    def active_for_topic(self, topic_key: str) -> list[sqlite3.Row]:
        conn = self._connect()
        try:
            return conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE topic_key=? AND status='active'",
                (topic_key,),
            ).fetchall()
        finally:
            conn.close()

    def mark_reply(self, topic_key: str, profile: str) -> Optional[str]:
        """Mark ``profile`` as replied in an active listen; returns the
        completed listen_id when all expected agents have replied — AND
        gone quiet (Evan 2026-12-02 quiescence law).

        A reply mark only finalizes the listen after ``LISTEN_QUIET_SECONDS``
        have passed with no further activity from any expected agent. Any new
        reply-processing in the topic (an expected agent still mid-turn, or a
        follow-up message) restarts the quiet window. An agent whose turn is
        still running therefore can never close the listen by finishing one
        message — the finalize waits for total silence.
        """
        conn = self._connect()
        completed: Optional[str] = None
        try:
            rows = self.active_for_topic(topic_key)
            now = int(time.time())
            for row in rows:
                expected = json.loads(row["expected"])
                if profile not in expected:
                    # Not an expected agent, but still topic activity: restart
                    # the quiet window of any listen that is one-mark-from-done
                    # (a straggler's second message must never finalize early).
                    self._touch_quiet_window(conn, row, now)
                    continue
                replies = json.loads(row["replies"])
                if replies.get(profile):
                    self._touch_quiet_window(conn, row, now)
                    continue
                replies[profile] = 1
                quiet_until = now + LISTEN_QUIET_SECONDS
                with conn:
                    conn.execute(
                        f"UPDATE {LISTEN_TABLE} SET replies=?, quiet_until=? "
                        f"WHERE listen_id=?",
                        (json.dumps(replies), quiet_until, row["listen_id"]),
                    )
                if all(replies.get(p) for p in expected):
                    # The FINAL reply waits for the quiet window (quiescence
                    # law, Evan 2026-12-02). But a listen whose expected set
                    # is a single agent must still complete in-line — the
                    # mark IS the silence, and deferring it to the sweeper
                    # would leave single-agent listens hanging for a full
                    # window with nobody left to speak.
                    if len(expected) == 1 or now >= int(row["quiet_until"] or 0):
                        completed = self.finalize(row["listen_id"], expired=False)
                    # else: all-replied, but the quiet window is still open —
                    # the sweeper (finalize_quiet) finalizes once it expires.
            return completed
        finally:
            conn.close()

    def _touch_quiet_window(self, conn, row, now: int) -> None:
        """Any expected-agent activity restarts the quiet window."""
        try:
            expected = json.loads(row["expected"])
            replies = json.loads(row["replies"])
            if not all(replies.get(p) for p in expected):
                return  # quiet window only matters once everyone replied
            with conn:
                conn.execute(
                    f"UPDATE {LISTEN_TABLE} SET quiet_until=? WHERE listen_id=?",
                    (now + LISTEN_QUIET_SECONDS, row["listen_id"]),
                )
        except Exception:
            logger.debug("listen quiet-window touch failed", exc_info=True)

    def finalize(self, listen_id: str, *, expired: bool) -> str:
        """Mark done; wake the AIC. Returns the listen_id."""
        conn = self._connect()
        try:
            row = conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE listen_id=?", (listen_id,)
            ).fetchone()
            if row is None or row["status"] != "active":
                return listen_id
            with conn:
                conn.execute(
                    f"UPDATE {LISTEN_TABLE} SET status='done', finished_at=? "
                    "WHERE listen_id=?",
                    (int(time.time()), listen_id),
                )
        finally:
            conn.close()
        _wake_aic_for_completion(row, expired=expired)
        return listen_id

    def finalize_expired(self, now: Optional[int] = None) -> list[str]:
        """Finalize every active listen past its deadline — plus every
        all-replied listen whose quiet window has elapsed (quiescence law,
        Evan 2026-12-02: completion requires ALL agents to go silent, not
        merely to have posted once)."""
        now = int(time.time()) if now is None else int(now)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE status='active' AND deadline<=?",
                (now,),
            ).fetchall()
        finally:
            conn.close()
        finalized = []
        for row in rows:
            finalized.append(self.finalize(row["listen_id"], expired=True))
        # Quiet window: all-replied AND silent for LISTEN_QUIET_SECONDS.
        finalized.extend(self.finalize_quiet(now=now))
        return finalized

    def finalize_quiet(self, now: Optional[int] = None) -> list[str]:
        """Finalize all-replied listens whose quiet window has elapsed.

        ``mark_reply`` refuses to finalize while any expected agent may still
        be processing; this sweep (run by the deadline sweeper loop) closes
        those listens once total silence has held.
        """
        now = int(time.time()) if now is None else int(now)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM {LISTEN_TABLE} WHERE status='active'"
            ).fetchall()
        finally:
            conn.close()
        finalized = []
        for row in rows:
            try:
                expected = json.loads(row["expected"])
                replies = json.loads(row["replies"])
            except (TypeError, ValueError):
                continue
            if not expected or not all(replies.get(p) for p in expected):
                continue
            if now < int(row["quiet_until"] or 0):
                continue  # window still open — agent activity may still land
            finalized.append(self.finalize(row["listen_id"], expired=False))
        return finalized

    def maybe_bump_unanswered(self, now: Optional[int] = None) -> list[str]:
            """Nudge mentioned agents that have not replied by the bump point.

            One nudge per agent per listen (tracked in ``bumped``). Runs from the
            deadline sweeper. Returns the list of bumped profile names.
            """
            now = int(time.time()) if now is None else int(now)
            conn = self._connect()
            bumped_all: list[str] = []
            try:
                rows = conn.execute(
                    f"SELECT * FROM {LISTEN_TABLE} WHERE status='active'",
                ).fetchall()
                for row in rows:
                    expected = json.loads(row["expected"])
                    replies = json.loads(row["replies"])
                    deadline_s = int(row["deadline_seconds"] or LISTEN_DEADLINE_SECONDS)
                    # Bump point = REAL ELAPSED time since the listen began,
                    # floored. The old deadline-anchored math produced a bump
                    # point in the past whenever the stored deadline was 0 or
                    # stale — nudging agents within seconds of the prompt.
                    created = int(row["created_at"] or 0)
                    bump_at = created + max(
                        int(deadline_s * LISTEN_BUMP_FRACTION),
                        LISTEN_BUMP_MIN_SECONDS,
                    )
                    if now < bump_at:
                        continue
                    try:
                        bumped = json.loads(row["bumped"] or "[]")
                    except (TypeError, ValueError):
                        bumped = []
                    for prof in expected:
                        if replies.get(prof) or prof in bumped:
                            continue
                        target = _wake_target(prof, _row_source(row["topic_key"]))
                        if not target:
                            continue
                        try:
                            run = subprocess.run(
                                ["hermes", "send", "-t", target, "--json", _BUMP_PROMPT],
                                capture_output=True,
                                text=True,
                                timeout=60,
                            )
                        except (OSError, subprocess.TimeoutExpired) as exc:
                            logger.warning("listen bump to %s failed: %s", prof, exc)
                            continue
                        if run.returncode != 0:
                            logger.warning(
                                "listen bump to %s failed (exit %d): %s",
                                prof,
                                run.returncode,
                                (run.stderr or run.stdout or "")[-300:],
                            )
                            continue
                        bumped.append(prof)
                        bumped_all.append(prof)
                    with conn:
                        conn.execute(
                            f"UPDATE {LISTEN_TABLE} SET bumped=? WHERE listen_id=?",
                            (json.dumps(bumped), row["listen_id"]),
                        )
            finally:
                conn.close()
            return bumped_all


def _wake_aic_for_completion(row, *, expired: bool) -> None:
    """Wake the AIC with the listen-complete summary in the topic."""
    replies = json.loads(row["replies"])
    expected = json.loads(row["expected"])
    replied = [p for p in expected if replies.get(p)]
    missing = [p for p in expected if not replies.get(p)]
    if expired:
        state = (
            f"Your listen deadline expired. {len(replied)}/{len(expected)} "
            f"mentioned agents replied."
        )
    else:
        state = "All mentioned agents replied."
    message = (
        f"{_LISTEN_COMPLETE_PROMPT}\n"
        f"\n{state}\n"
        f"Participants: {', '.join(expected)}\n"
        f"Replied: {', '.join(replied) if replied else '(none)'}\n"
    )
    if missing:
        message += f"Did not reply: {', '.join(missing)}\n"

    # Build a minimal source-like object for the wake target.
    topic = row["topic_key"]
    parts = topic.split(":")
    if len(parts) >= 3:
        platform, chat_id, thread_id = parts[0], parts[1], ":".join(parts[2:])
    elif len(parts) == 2:
        platform, chat_id, thread_id = parts[0], parts[1], ""
    else:
        logger.warning("listen completion wake skipped: bad topic_key %s", topic)
        return
    source = type(
        "Source",
        (),
        {
            "platform": platform,
            "chat_id": chat_id,
            "thread_id": thread_id or None,
        },
    )()
    target = _wake_target(row["aic"], source)
    if not target:
        logger.warning("listen completion wake skipped: no target for %s", row["aic"])
        return
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", message],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("listen completion wake to %s failed: %s", row["aic"], exc)
        return
    if run.returncode != 0:
        logger.warning(
            "listen completion wake to %s failed (exit %d): %s",
            row["aic"],
            run.returncode,
            (run.stderr or run.stdout or "")[-300:],
        )


def purge_stale_listens(active_profiles=None) -> int:
    """Close ACTIVE listens that cannot complete. Idempotent.

    A listen is in-memory state: it suppresses the listener's tool calls and
    the listening agent (the AIC) owns its lifecycle. When that process dies
    (gateway restart, crash) nothing will ever sweep the row, so it would
    keep nudging and waking agents forever (Evan 2026-12-02: "stale listeners
    should never survive a restart"). Two cases are stale:

    1. ``deadline`` has passed (or was never set).
    2. The AIC is no longer hosted here — ``active_profiles`` is the set of
       profiles this gateway serves. A listen whose owner is gone can never
       emit its completion, so it is a zombie even before the deadline.

    Call once at gateway startup; the deadline sweeper covers the live case.
    Returns the number of listens expired.
    """
    now = int(time.time())
    active_profiles = {str(p).strip().lower() for p in (active_profiles or []) if str(p).strip()}
    conn = ListenStore()._connect()
    expired = 0
    try:
        rows = conn.execute(
            f"SELECT * FROM {LISTEN_TABLE} WHERE status='active'"
        ).fetchall()
        for row in rows:
            deadline = int(row["deadline"] or 0)
            aic = str(row["aic"] or "").strip().lower()
            if deadline and now < deadline and (not active_profiles or aic in active_profiles):
                continue
            try:
                ListenStore().finalize(row["listen_id"], expired=True)
                expired += 1
                logger.info(
                    "purged stale listen %s (deadline=%s, created=%s, aic=%s)",
                    row["listen_id"], deadline, row["created_at"], aic,
                )
            except Exception:
                logger.warning("stale listen purge failed for %s", row["listen_id"], exc_info=True)
    finally:
        conn.close()
    return expired


def maybe_process_complete(event, profile: Optional[str] = None) -> Optional[str]:
    """Hook for ``on_processing_complete``: mark the acting agent as replied.

    Returns the listen_id completed by this reply, if any.
    """
    if getattr(event, "internal", False):
        return None
    source = getattr(event, "source", None)
    if source is None:
        return None
    topic_key = topic_key_for_source(source)
    if topic_key is None:
        return None
    prof = (profile or getattr(source, "profile", "") or "").strip().lower()
    if not prof:
        return None
    try:
        store = ListenStore()
        # Per-message AIC wake (Evan H6): every message from a mentioned
        # agent reaches the AIC as its own small wake — "<agent> replied to
        # topic: <message>" — not a digest. AIC's own turns never wake
        # (prof is only checked against the EXPECTED set).
        #
        # FRESHNESS (Evan 2026-12-02: "It saw his previous turn end and
        # triggered"). on_processing_complete fires for ANY turn ending in the
        # topic, including one that was already running when the listen began.
        # Such a turn cannot be a reply to the listen prompt, and counting it
        # let a still-working agent close the listen. A reply only counts when
        # the agent's latest assistant message post-dates the listen start.
        rows = store.active_for_topic(topic_key)
        fresh = []
        for row in rows:
            expected = json.loads(row["expected"])
            if prof not in expected:
                continue
            text, ts = _latest_reply(prof, topic_key)
            if ts and ts < int(row["created_at"] or 0):
                logger.debug(
                    "listen reply ignored: %s's latest message predates the "
                    "listen (ts=%.0f created=%s) — stale turn end",
                    prof, ts, row["created_at"],
                )
                continue
            _wake_aic_for_reply(row, prof, text)
            fresh.append(row)
        if not fresh and rows:
            # A stale turn end must not touch the reply marks at all — it is
            # not a reply, and counting it closed the listen under a still-
            # working agent (Evan 2026-12-02).
            return None
        return store.mark_reply(topic_key, prof)
    except Exception:
        logger.warning("listen reply marking failed", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Production wiring (2026-12-01, Zephyr review findings 1-3)
# ---------------------------------------------------------------------------

# LISTEN_DEADLINE_SECONDS / LISTEN_BUMP_FRACTION / _BUMP_PROMPT are defined
# at module top: ListenStore.start() uses LISTEN_DEADLINE_SECONDS as a default
# argument, which is evaluated at class-definition time.

_LISTEN_REPLY_PROMPT = (
    "No action required unless a correction should be stated, which should "
    "be done by mentioning the agent with @. Make no tool calls while "
    "listening."
)


def topic_key_for_env() -> Optional[str]:
    """Topic key for the CURRENT session, from gateway session env.

    The listen command runs inside the caller's session; this is how it
    learns which topic the tracking row belongs to (finding 1: the row was
    never created, so reply tracking could never fire).
    """
    try:
        from gateway.session_context import get_session_env
    except Exception:  # pragma: no cover - stripped env
        return None
    platform = (get_session_env("HERMES_SESSION_PLATFORM", "") or "").strip()
    chat_id = (get_session_env("HERMES_SESSION_CHAT_ID", "") or "").strip()
    thread_id = (get_session_env("HERMES_SESSION_THREAD_ID", "") or "").strip()
    if not platform or not chat_id:
        return None
    return f"{platform}:{chat_id}:{thread_id}"


def start_for_current_session(
    *,
    board_slug: str,
    aic: str,
    expected: list[str],
    deadline_seconds: int = LISTEN_DEADLINE_SECONDS,
) -> Optional[str]:
    """Create the listen_state row for the caller's current topic.

    Returns the listen_id, or None when the session has no shared-chat topic
    (DM/CLI) — a listen is a topic-scoped construct by definition.
    """
    topic_key = topic_key_for_env()
    if not topic_key:
        return None
    deadline = int(time.time()) + int(deadline_seconds)
    try:
        return ListenStore().start(
            board_slug=board_slug,
            topic_key=topic_key,
            aic=aic,
            expected=list(expected),
            deadline=deadline,
        )
    except Exception:
        logger.warning("listen state creation failed", exc_info=True)
        return None


def _latest_reply(profile: str, topic_key: str) -> tuple[str, float]:
    """Best-effort: the agent's most recent reply text + its timestamp.

    Per-message wakes carry the message itself (Evan H6: small messages beat
    a digest), so read the last assistant turn out of the sender's own
    session DB — the same cross-profile read the wake resolver already does.
    The timestamp matters for the freshness rule: a turn that ENDED after a
    listen began may still be a turn that STARTED before it (Evan
    2026-12-02: "It saw his previous turn end and triggered").
    """
    parts = topic_key.split(":")
    if len(parts) < 3:
        return "", 0.0
    chat_id = parts[1]
    thread_id = ":".join(parts[2:]) if len(parts) > 2 else ""
    try:
        from hermes_cli.profiles import get_profile_dir

        db_path = get_profile_dir(profile) / "state.db"
        if not db_path.exists():
            return "", 0.0
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT m.content, m.timestamp FROM messages m "
                "JOIN sessions s ON s.id=m.session_id "
                "WHERE s.chat_id=? AND (s.thread_id=? OR ?='') AND m.role='assistant' "
                "ORDER BY m.id DESC LIMIT 1",
                (chat_id, thread_id, thread_id),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return "", 0.0
        try:
            ts = float(row[1] or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        return (row[0] or "").strip(), ts
    except Exception:
        logger.debug("listen reply read failed", exc_info=True)
        return "", 0.0


def _wake_aic_for_reply(row, profile: str, text: str) -> bool:
    """Per-message listen wake: '<agent> replied to topic: <message>'."""
    body = text if text else "(reply posted in the topic)"
    if len(body) > 1500:
        body = body[:1500] + " …"
    message = f"{profile} replied to topic:\n---\n{body}\n---\n{_LISTEN_REPLY_PROMPT}"
    return _send_wake(row["topic_key"], row["aic"], message)


def _row_source(topic_key: str):
    """Rebuild a minimal source object from a stored topic_key."""
    parts = topic_key.split(":")
    if len(parts) < 2:
        return None
    platform, chat_id = parts[0], parts[1]
    thread_id = ":".join(parts[2:]) if len(parts) > 2 else ""
    return type(
        "Source",
        (),
        {"platform": platform, "chat_id": chat_id, "thread_id": thread_id or None},
    )()


def _send_wake(topic_key: str, aic: str, message: str) -> bool:
    """Deliver a listen wake to ``aic`` inside ``topic_key``.

    No visible copy (Evan 2026-12-02, same law as mention wakes): the wake
    body IS the agent's own reply, which the operator already saw posted in
    this topic. The copy was the "[wintermute] neo replied to topic: …"
    duplicate in the thread. A listen wake is same-topic by construction —
    ``_wake_target`` builds the target from this topic — so the copy can never
    carry information the operator lacks. Same-topic suppression in
    ``send_cmd`` cannot do this by itself: the subprocess has no session
    ContextVars (threads do not inherit them), so it declares the skip here
    where the topology is known. Tells keep their copy — their body is a tool
    call the user can see nowhere else.
    """
    parts = topic_key.split(":")
    if len(parts) < 3:
        return False
    platform, chat_id = parts[0], parts[1]
    thread_id = ":".join(parts[2:])
    source = type(
        "Source", (), {"platform": platform, "chat_id": chat_id, "thread_id": thread_id}
    )()
    target = _wake_target(aic, source)
    if not target:
        return False
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", message],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "HERMES_SEND_SKIP_COPY": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("listen wake to %s failed: %s", aic, exc)
        return False
    if run.returncode != 0:
        logger.warning(
            "listen wake to %s failed (exit %d): %s",
            aic,
            run.returncode,
            (run.stderr or run.stdout or "")[-300:],
        )
        return False
    return True


def maybe_bump_unanswered(now: Optional[int] = None) -> list[str]:
    """Module-level wrapper for the deadline sweeper (never raises)."""
    try:
        return ListenStore().maybe_bump_unanswered(now=now)
    except Exception:
        logger.warning("listen bump sweep failed", exc_info=True)
        return []


async def finalize_expired_forever(interval_s: float = 60.0) -> None:
    """Deadline sweeper (finding 2: finalize_expired was dead code).

    Runs for the gateway's lifetime; cancelled with the other background
    tasks on stop.
    """
    import asyncio

    while True:
        try:
            await asyncio.sleep(interval_s)
            finalized = ListenStore().finalize_expired()
            if finalized:
                logger.info("listen deadline sweep finalized %d listen(s)", len(finalized))
            bumped = maybe_bump_unanswered()
            if bumped:
                logger.info("listen sweep bumped %d silent agent(s): %s", len(bumped), ", ".join(bumped))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("listen deadline sweep failed", exc_info=True)
