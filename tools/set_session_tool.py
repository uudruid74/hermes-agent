#!/usr/bin/env python3
"""Session Metadata Tool — set session-level state.

Arguments (all optional):
    subject: str       — topic change; resets temperature to default if no temp arg
    note: str          — memorable observation → fabric_write
    temperature: float — set session temperature (0.0–2.0)
    ego: str|float     — one of [poor, low, normal, happy, loved] or a numeric delta in [-1.0, 1.0]
                         (deltas computed by system, reason goes to note)
"""

import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


# Map ego words to mood deltas
_EGO_DELTA = {
    "poor": -1.0,
    "low": -0.5,
    "normal": 0.0,
    "happy": 0.5,
    "loved": 1.0,
}

# Regex to match ego word only (no reason after it — reason goes to note)
_EGO_PARSE_RE = re.compile(r"^\s*(poor|low|normal|happy|loved)\s*$", re.IGNORECASE)


def _parse_ego(raw) -> Optional[tuple[str, float]]:
    """Parse an ego tagword or numeric delta into (word_lower, delta).
    If raw is a string, it must be one of the ego words.
    If raw is a number, it is clamped to [-1.0, 1.0] and rounded to the nearest 0.5,
    then mapped to the corresponding ego word.
    Returns None if the string is not a recognized ego word.
    """
    # Handle numeric input: treat as delta
    if isinstance(raw, (int, float)):
        # Clamp to [-1.0, 1.0]
        delta = max(-1.0, min(1.0, float(raw)))
        # Round to nearest 0.5
        delta = round(delta * 2) / 2
        # Map to word
        for word, d in _EGO_DELTA.items():
            if d == delta:
                return word, delta
        # Fallback (should not happen)
        return "normal", 0.0
    # Handle string input
    if isinstance(raw, str):
        m = _EGO_PARSE_RE.match(raw.strip())
        if not m:
            return None
        word = m.group(1).lower()
        delta = _EGO_DELTA.get(word, 0.0)
        return word, delta
    return None


def _is_kimi_provider(agent) -> bool:
    provider = (getattr(agent, "provider", "") or "").lower()
    return provider in {"kimi-coding", "kimi-coding-cn"}


def _validate_listen_prompt(prompt: str, agent_name: str) -> tuple[Optional[str], list[str]]:
    """Validate a listen prompt against the phase-2 rules.

    Returns (error, mentioned_profiles). Rules (Evan 2026-12-01):
    - the prompt must @-mention at least ONE other agent;
    - mentioning the CALLING agent is an error listing the known profiles.
    """
    mentioned: list[str] = []
    profiles: set[str] = set()
    from gateway.mention_aliases import AliasRegistry

    try:
        from gateway.mention_aliases import load_registry

        registry = load_registry()
        mentioned = registry.mentions(prompt)
        profiles = set(registry.profiles) or set(registry.profile_to_handle)
    except Exception:
        registry = AliasRegistry.from_config()
        mentioned = registry.mentions(prompt)
        profiles = set(registry.profiles) or set(registry.profile_to_handle)
    if not mentioned:
        return (
            "listen prompt must @-mention at least one other agent "
            "(e.g. '@gopher').",
            [],
        )
    self_lower = agent_name.strip().lower()
    if self_lower in mentioned:
        known = ", ".join(sorted(profiles)) or "(none known)"
        return (
            f"listen prompt mentions the calling agent ({agent_name}) — that "
            f"is an error. Known profiles: {known}",
            [],
        )
    return None, mentioned


def _current_board_slug() -> str:
    """Resolve the ambient board slug for AIC storage."""
    slug = (os.environ.get("HERMES_KANBAN_BOARD") or "").strip()
    return slug or "default"


def _store_agent_in_charge(board_slug: str, agent_name: str) -> str:
    """Persist the Agent-In-Charge on the shared project (board) record."""
    key = f"aic:{board_slug}"
    try:
        from hermes_cli.kanban_db import connect

        conn = connect()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO board_state (key, value) VALUES (?, ?)",
                (key, agent_name),
            )
        return key
    except Exception as exc:
        return f"aic store failed ({exc})"


def _get_session_task_id(agent) -> Optional[str]:
    """Read task_id from session state.db."""
    session_id = getattr(agent, "session_id", None) or os.environ.get("HERMES_SESSION_ID")
    if not session_id:
        return None
    try:
        from hermes_state import SessionDB
        db = SessionDB()
        with db._read_ctx() as c:
            row = c.execute(
                "SELECT task_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row:
            return row["task_id"] if isinstance(row, dict) else row[0]
    except Exception:
        pass
    return None


def _comment_on_task(task_id: str, agent_name: str, body: str) -> None:
    """Add a comment to a kanban task (internal note, not hermes kanban tool)."""
    if not task_id:
        return
    try:
        from hermes_cli.kanban_db import kanban_db_path
        import sqlite3, time
        kdb = sqlite3.connect(str(kanban_db_path()))
        with kdb as conn:
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                (task_id, agent_name, body, int(time.time())),
            )
            conn.commit()
    except Exception:
        pass


def set_session_tool(
    agent,
    subject: Optional[str] = None,
    note: Optional[str] = None,
    temperature: Optional[float] = None,
    ego: Optional[str] = None,
    listen: Optional[str] = None,
) -> str:
    """Set one or more session-level metadata values."""
    changes = []
    agent_name = getattr(agent, "agent_name", None) or "agent"
    session_id = getattr(agent, "session_id", None) or os.environ.get("HERMES_SESSION_ID")
    task_id = _get_session_task_id(agent)

    # ── temperature ──
    if temperature is not None:
        if _is_kimi_provider(agent):
            changes.append("temperature: null (kimi unsupported)")
        elif agent is None:
            changes.append("temperature: skipped (no agent)")
        elif 0.0 <= temperature <= 2.0:
            prev = getattr(agent, "_session_temperature", None)
            agent._session_temperature = temperature
            changes.append(f"temperature: {prev} → {temperature}")
        else:
            changes.append(f"temperature: {temperature} out of range (0.0–2.0), unchanged")

    # ── subject ──
    actual_subject = subject
    if subject is not None:
        changes.append(f"subject: {subject}")
        if temperature is None and agent is not None:
            agent._session_temperature = None
    elif task_id and session_id and subject is None:
        # Auto-set subject from kanban task title
        try:
            from hermes_cli.kanban_db import kanban_db_path
            import sqlite3
            kdb = sqlite3.connect(str(kanban_db_path()))
            with kdb as conn:
                row = conn.execute(
                    "SELECT title FROM tasks WHERE id = ?", (task_id,)
                ).fetchone()
            if row:
                actual_subject = dict(row).get("title", "") if isinstance(row, dict) else row[0]
        except Exception:
            pass

    # Persist subject to DB
    if actual_subject and session_id:
        try:
            from hermes_state import SessionDB
            db = SessionDB()
            db.set_session_subject(session_id, actual_subject)
        except Exception:
            pass

    # If no explicit subject was given but we auto-set one, log it
    if subject is None and actual_subject:
        changes.append(f"subject: {actual_subject} (from task)")

    # ── note → fabric ──
    if note is not None:
        try:
            full_note = note

            # If ego is set, include ego tag with the note
            if ego is not None:
                parsed = _parse_ego(ego)
                if parsed:
                    word, delta = parsed
                    full_note = f"{note}  [ego: {word}]"

            # Include task_id in fabric write when available
            fabric_content = full_note
            if task_id:
                fabric_content = f"[task:{task_id}] {full_note}"

            from tools.registry import registry
            registry.dispatch(
                "fabric_write",
                {"type": "note", "content": fabric_content, "summary": full_note[:80]},
            )
            changes.append("note: persisted")
        except Exception as e:
            changes.append(f"note: write failed ({e})")

    # ── ego → mood + agent rating ──
    if ego is not None and agent is not None:
        parsed = _parse_ego(ego)
        if parsed:
            word, delta = parsed
            try:
                from hermes_state import SessionDB
                db = SessionDB()

                new_mood = 0.0
                if session_id:
                    new_mood = db.set_session_mood(session_id, delta)
                    changes.append(f"mood: {delta:+.1f} → {new_mood:.2f}")

                # Update agent rating (cross-session)
                agent_name_rating = getattr(agent, "agent_name", None)
                if not agent_name_rating:
                    try:
                        from hermes_cli.profiles import get_active_profile_name
                        agent_name_rating = get_active_profile_name() or "neo"
                    except Exception:
                        agent_name_rating = "neo"

                new_rating = db.update_agent_rating(agent_name_rating, delta)
                db.set_agent_last_ego(agent_name_rating, word)
                changes.append(f"rating: {new_rating:.1f} ({delta:+.1f})")

                # Tag session for Telegram ego-tagging
                if session_id:
                    try:
                        from gateway.platforms.telegram import TelegramAdapter
                        TelegramAdapter._ego_tag_session(session_id)
                    except Exception:
                        pass

                # Build ego tag for injection
                ego_tag = f"<ego>{word} (mood {new_mood:+.2f}, rating {new_rating:.1f})</ego>"
                agent._last_ego_tag = ego_tag

            except Exception as e:
                changes.append(f"ego: persist failed ({e})")
        else:
            changes.append(f"ego: unrecognized — must be poor|low|normal|happy|loved")

    # ── Log to kanban task when running ──
    if task_id:
        comment_parts = []
        if subject is not None:
            comment_parts.append(f"Subject: {subject}")
        if ego is not None and _parse_ego(ego):
            word, delta = _parse_ego(ego)
            comment_parts.append(f"Ego: {word} (mood {delta:+.1f})")
        if note is not None:
            comment_parts.append(f"Note: {note}")

        if comment_parts:
            _comment_on_task(task_id, agent_name, "; ".join(comment_parts))

    # ── listen → Agent-In-Charge (phase 2, t_4aacbaac step 5) ──
    listen_changes = []
    if listen is not None:
        error, mentioned = _validate_listen_prompt(listen, agent_name)
        if error:
            listen_changes.append(f"listen: rejected — {error}")
        else:
            board_slug = _current_board_slug()
            stored = _store_agent_in_charge(board_slug, agent_name)
            # Create the listen_state row so reply tracking and the deadline
            # can actually fire (Zephyr review finding 1: the row was never
            # created, making the whole completion path dead code).
            from gateway.listen import start_for_current_session

            listen_id = start_for_current_session(
                board_slug=board_slug, aic=agent_name, expected=list(mentioned)
            )
            if listen_id:
                changes.append(f"listen: tracking started (listen_id {listen_id})")
            else:
                changes.append(
                    "listen: NO tracking — session has no shared-chat topic "
                    "(DM/CLI); replies cannot be tracked"
                )
            changes.append(
                f"listen: AIC={agent_name} on board '{board_slug}' "
                f"(stored key {stored}); mentioned: {', '.join(mentioned)}"
            )
            # Post the prompt to the current topic as a REGULAR message (not
            # the params echo) — "the prompt should be sent to the topic like
            # a regular message" (Evan 2026-12-02).
            _post_listen_prompt(agent, listen)
            # Wake the mentioned agents. The channel post is a BOT message,
            # invisible to other bots (Telegram anti-loop), so the wake is
            # their actual delivery: it carries the prompt text and states
            # that a reply IS required (Evan 2026-12-02).
            _wake_listen_mentions(listen, agent_name)
    changes.extend(listen_changes)

    # ── Params echo (Evan, 2026-09-21): the tool result itself carries a copy
    # of every argument passed, so the user can see what is being set. ──
    params = {}
    if subject is not None:
        params["subject"] = subject
    if temperature is not None:
        params["temperature"] = temperature
    if ego is not None:
        params["ego"] = ego
    if note is not None:
        params["note"] = note if len(note) <= 300 else note[:297] + "..."
    if listen is not None:
        params["listen"] = listen if len(listen) <= 300 else listen[:297] + "..."

    # ── In-process system message to the user's chat (Evan, 2026-09-21) ──
    # Deliver the params copy as a PERSISTED chat message via the live
    # gateway adapter — no subprocess, no hermes send. Best-effort: any
    # failure (no runner, not connected, no chat destination) is silent.
    _send_params_system_message(agent, params)

    if not changes:
        return json.dumps({"message": "set_session called with no arguments"})

    return json.dumps({"params": params, "changes": changes})


def _post_to_session_chat(agent, message: str) -> None:
    """Post ``message`` to the caller's current chat/topic via the live
    gateway adapter (in-process, best-effort, never raises).

    Used ONLY by the set_session params echo. The listen prompt is posted
    through :func:`_post_listen_prompt` (no params echo, real wake).
    Every bail path logs at WARNING (2026-12-02: the prompt silently never
    went out and every path below swallowed the reason — silent failures are
    banned; this function is the regression guard).
    """
    if not message:
        return
    try:
        import asyncio

        from gateway.session_context import get_session_env
        from gateway.run import _gateway_runner_ref
        from agent.async_utils import safe_schedule_threadsafe

        platform_name = get_session_env("HERMES_SESSION_PLATFORM", "").strip()
        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "").strip()
        thread_id = get_session_env("HERMES_SESSION_THREAD_ID", "").strip()
        if not platform_name or not chat_id:
            logger.warning(
                "session chat post dropped: no destination (platform=%r chat_id=%r thread=%r)",
                platform_name, chat_id, thread_id,
            )
            return
        send_metadata = {"thread_id": thread_id} if thread_id else None

        runner = _gateway_runner_ref()
        if runner is None:
            logger.warning("session chat post dropped: no live gateway runner")
            return
        from gateway.config import Platform

        try:
            adapter = runner.adapters.get(Platform(platform_name))
        except (ValueError, KeyError):
            logger.warning("session chat post dropped: unknown platform %r", platform_name)
            return
        if adapter is None:
            logger.warning(
                "session chat post dropped: no adapter for %r (have %s)",
                platform_name, list(getattr(runner, "adapters", {}) or {}),
            )
            return

        loop = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = getattr(runner, "_gateway_loop", None)
        if loop is not None and not loop.is_closed():
            fut = safe_schedule_threadsafe(
                adapter.send(chat_id, message, metadata=send_metadata), loop,
                logger=logger,
                log_message="session chat post failed",
                log_level=logging.WARNING,
            )
            if fut is None:
                logger.warning("session chat post failed to schedule for %s:%s", chat_id, thread_id)
        else:
            from model_tools import _run_async

            _run_async(adapter.send(chat_id, message, metadata=send_metadata))
        logger.info("session chat post -> %s:%s (%d chars)", chat_id, thread_id, len(message))
    except Exception:
        logger.warning("session chat post failed", exc_info=True)


def _post_listen_prompt(agent, prompt: str) -> None:
    """Post the listen prompt to the caller's topic as a REGULAR message.

    Distinct from :func:`_post_to_session_chat` (the params echo): the prompt
    must arrive in the channel as a plain message, not wrapped in a
    "📝 set_session: listen: …" echo (Evan 2026-12-02: "it was wrapped like a
    tell message, which it should not have been"). Same in-process adapter
    delivery; every bail path logs at WARNING (silent drops are banned).
    """
    _post_to_session_chat(agent, prompt)


def _wake_listen_mentions(prompt: str, self_profile: str) -> list[str]:
    """Wake the agents the listen prompt @-mentions (Evan 2026-12-02).

    The channel post is a BOT message — invisible to other bots (Telegram
    anti-loop) — so the wake is the mentioned agent's actual delivery. The
    payload is the prompt text ONLY: no injected directive. Telling the agent
    to "reply by @-mentioning" made every woken agent answer with a mention,
    which re-fired the scanner and produced the mention-reply loop Evan killed
    on 2026-12-02 ("mentions do not tell the agent to reply with another
    mention and those nudges are all wrong").
    Never raises; failures are logged and returned as an empty list.
    """
    if not prompt:
        return []
    try:
        from types import SimpleNamespace

        from gateway.session_context import get_session_env
        from gateway.mention_wake import fire_agent_output_mention_wakes

        source = SimpleNamespace(
            platform=(get_session_env("HERMES_SESSION_PLATFORM", "") or "").strip(),
            chat_id=(get_session_env("HERMES_SESSION_CHAT_ID", "") or "").strip(),
            chat_type=(get_session_env("HERMES_SESSION_CHAT_TYPE", "") or "").strip(),
            thread_id=(get_session_env("HERMES_SESSION_THREAD_ID", "") or "").strip(),
        )
        if not source.platform or not source.chat_id:
            logger.warning(
                "listen mentions NOT woken: no session destination "
                "(platform=%r chat_id=%r)",
                source.platform,
                source.chat_id,
            )
            return []
        # NO injected directive: the prompt text alone is the delivery. A
        # "reply by @-mentioning" line made every woken agent answer with a
        # mention and re-fired the scanner (mention-reply loop, 2026-12-02).
        return fire_agent_output_mention_wakes(
            prompt,
            source,
            self_profile=(self_profile or "").strip().lower(),
        )
    except Exception:
        logger.warning("listen mention wake failed", exc_info=True)
        return []


def _send_params_system_message(agent, params: dict) -> None:
    """Deliver the set_session params echo as a chat system message.

    Uses the live gateway adapter directly (in-process) when the session
    context carries a platform + chat destination. The coroutine is scheduled
    on the gateway's event loop (worker threads have no running loop and the
    adapter's bot object is bound to the gateway loop), never created fresh —
    a new loop fails with 'Event bound to a different event loop'.
    Never raises.
    """
    if not params:
        return
    msg = "📝 set_session: " + " | ".join(
        f"{k}: {v}" for k, v in params.items()
    )
    _post_to_session_chat(agent, msg)


# --- Schema ---

SET_SESSION_SCHEMA = {
    "name": "set_session",
    "description": (
        "Set session-level metadata. All arguments optional. "
        "Pass 'temperature' (0.0–2.0) to change sampling temperature. "
        "Pass 'subject' to note a topic change (resets temperature to default "
        "if no explicit temperature given). "
        "Pass 'note' to persist a memorable observation to fabric. "
        "Pass 'ego' to set your emotional state: one of "
        "[poor, low, normal, happy, loved], or a numeric delta in "
        "[-1.0, 1.0] (clamped and rounded to the nearest 0.5). "
        "System computes deltas automatically. "
        "Pass 'listen' with a prompt that @-mentions at least one OTHER agent "
        "to appoint yourself Agent-In-Charge and post the prompt to this "
        "topic; mentioned agents are woken per message (phase 2)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "subject": {
                "type": "string",
                "description": "Topic change detected. Resets temperature to default if no temperature arg."
            },
            "note": {
                "type": "string",
                "description": "Memorable observation to persist to fabric."
            },
            "temperature": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 2.0,
                "description": "Set sampling temperature (0.0=deterministic, 1.0=balanced, 2.0=creative)."
            },
            "ego": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "number"}
                ],
                "description": "Emotional state: one of [poor, low, normal, happy, loved] or a numeric delta in [-1.0, 1.0]. System computes deltas."
            },
            "listen": {
                "type": "string",
                "description": (
                    "Prompt that @-mentions at least one OTHER agent; appoints "
                    "the caller Agent-In-Charge and posts the prompt to the "
                    "current topic so mentioned agents wake (phase 2)."
                ),
            },
        },
    },
}


# --- Registry ---

from tools.registry import registry

registry.register(
    name="set_session",
    toolset="session",
    schema=SET_SESSION_SCHEMA,
    handler=lambda args, **kw: set_session_tool(
        agent=kw.get("agent"),
        subject=args.get("subject"),
        note=args.get("note"),
        temperature=args.get("temperature"),
        ego=args.get("ego"),
        listen=args.get("listen"),
    ),
    emoji="📝",
)
