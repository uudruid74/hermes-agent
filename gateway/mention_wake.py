#!/usr/bin/env python3
"""Mention wake: an agent's OUTPUT that names another agent acts as a tell.

Evan 2026-12-02, the ruling that shapes this module:

- USER messages are never touched. A human's @-mention is delivered to the
  agent by the platform itself ("Telegram will deliver it"). ``fire_mention_wakes``
  is therefore a NO-OP — it must not call ``hermes send``, must not wrap the
  user's text, must not add the sender's name anywhere. There is no inbound
  wake.
- The ONLY wake is AGENT→AGENT: when an agent's own output @-mentions another
  agent. Telegram never delivers one bot's message to another bot, so the
  sender's gateway is the sole place that ever sees the text, and the wake
  (``hermes send -t`` carrying the agent's text verbatim) is the target's only
  channel. No envelope, no nudge, no reply directive.

Guards carried forward:
- REAL message text only; envelopes/transport are never scanned (a quoted
  mention re-fires storms).
- Never wake an agent for its own output (self-mention skip).
- Rate-limit per (topic, profile) pair.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

MENTION_WAKE_MIN_INTERVAL_SECONDS = 10.0

_SHARED_CHAT_TYPES = {"group", "supergroup", "channel"}


def _platform_value(platform) -> str:
    val = getattr(platform, "value", platform)
    return str(val or "").strip()


def _topic_key_from_source(source) -> Optional[str]:
    """Return a stable topic key for shared chats; None for DM/unknown."""
    if source is None:
        return None
    chat_type = str(getattr(source, "chat_type", "") or "").strip().lower()
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    platform = _platform_value(getattr(source, "platform", None))
    if not chat_id:
        return None
    if chat_type not in _SHARED_CHAT_TYPES and not thread_id:
        return None
    return f"{platform}:{chat_id}:{thread_id}"


def _topic_key(event) -> Optional[str]:
    """Return a stable topic key for shared chats; None for DM/unknown."""
    source = getattr(event, "source", None)
    return _topic_key_from_source(source)


def _wake_target(profile: str, event_or_source) -> Optional[str]:
    """Build ``profile:platform:chat[:thread]`` from the event/source chat."""
    source = getattr(event_or_source, "source", event_or_source)
    if source is None:
        return None
    platform = _platform_value(getattr(source, "platform", None))
    chat_id = str(getattr(source, "chat_id", "") or "").strip()
    thread_id = str(getattr(source, "thread_id", "") or "").strip()
    if not platform or not chat_id:
        return None
    target = f"{profile}:{platform}:{chat_id}"
    if thread_id:
        target = f"{target}:{thread_id}"
    return target


class MentionWakeLimiter:
    """Per (topic, profile) wake limiter, in-memory.

    Single-process gateway; a restart clears state (acceptable — the limiter
    is a storm guard, not an accounting ledger).
    """

    def __init__(self, min_interval: float = MENTION_WAKE_MIN_INTERVAL_SECONDS):
        self.min_interval = min_interval
        self._last: dict[tuple[str, str], float] = {}

    def allow(self, topic_key: str, profile: str) -> bool:
        now = time.monotonic()
        key = (topic_key, profile)
        last = self._last.get(key)
        if last is not None and (now - last) < self.min_interval:
            return False
        self._last[key] = now
        return True


_DEFAULT_LIMITER = MentionWakeLimiter()


# Per-turn dedupe (Evan 2026-12-02: "Make it fire immediately, not on turn
# completion").
#
# The scan now runs twice per turn — once per chunk of text the user is
# actually seeing (run.py::_interim_assistant_cb) and once at turn end as the
# safety net for a final answer that was never interim-delivered. Both can see
# the same mention. The limiter's 10-second window is too coarse to dedupe
# them: a single turn routinely outlasts 10s between the interim post and the
# final response, so the target would be woken twice for one mention.
_TURN_FIRED: dict[str, set[str]] = {}
_TURN_FIRED_LOCK = threading.Lock()
_TURN_FIRED_MAX_TURNS = 512


def _claim_turn_target(turn_key: str, profile: str) -> bool:
    """True the first time this ``(turn, profile)`` pair is seen, else False.

    ``turn_key`` is empty for callers that don't track turns (tests, scripts):
    they keep the old fire-every-call behaviour and rely on the limiter.
    """
    if not turn_key:
        return True
    with _TURN_FIRED_LOCK:
        fired = _TURN_FIRED.get(turn_key)
        if fired is None:
            if len(_TURN_FIRED) >= _TURN_FIRED_MAX_TURNS:
                # Bounded: old turn keys are useless once their turn ended and
                # nothing tells us when that was, so drop the whole map rather
                # than leak. A dropped key can only cause a duplicate wake in
                # the same instant it is dropped — the limiter still guards.
                _TURN_FIRED.clear()
            fired = _TURN_FIRED[turn_key] = set()
        if profile in fired:
            return False
        fired.add(profile)
        return True


def fire_mention_wakes(
    event,
    *,
    self_profile: Optional[str] = None,
    limiter: Optional[MentionWakeLimiter] = None,
) -> list[str]:
    """NO-OP (Evan 2026-12-02: "You don't need to call hermes send at all! I just
    told you. Telegram will deliver it").

    A human's message that @-mentions an agent is ALREADY delivered to that
    agent by the platform — the topic routes it. The wake existed to work
    around a delivery that was never missing, and its payload was a wrapper
    around the user's message ("X mentioned you in this topic…"), which Evan
    explicitly forbade: "Do not wrap my messages", "Do not touch the user
    messages at all".

    Kept as a named no-op so call sites and tests keep working and the
    reasoning survives; the mention→agent channel is pure topic routing.
    """
    return []


def _reply_handle(sender: str) -> str:
    """Wire handle for the wake envelope (``@bot`` when known, else the name).

    The target replies by @-mentioning, so the envelope must name the handle it
    can actually type. Falls back to the plain name so it never invents one.
    """
    try:
        from gateway.mention_aliases import load_registry

        handle = load_registry().handle_for(sender)
    except Exception:
        handle = None
    return f"@{handle}" if handle else sender


def _sender_name(event) -> Optional[str]:
    """Display name of the sender (human or agent), for the envelope.

    Accepts either a MessageEvent (``.source.user_name``) or a bare source
    object (``.user_name``) — the outbound scanner passes the source directly.
    """
    src = getattr(event, "source", None) or event
    return (getattr(src, "user_name", None) or "").strip() or None


def fire_agent_output_mention_wakes(
    text: Optional[str],
    source,
    *,
    self_profile: Optional[str] = None,
    limiter: Optional[MentionWakeLimiter] = None,
    turn_key: str = "",
) -> list[str]:
    """Wake every profile an agent's OUTPUT @-mentions (the agent→agent channel).

    Outbound counterpart of :func:`fire_mention_wakes`. The inbound scanner
    runs in every gateway that sees a human's message and fires only for each
    gateway's own profile (exactly-once). Agent output is different: Telegram
    never delivers one bot's message to another bot, so NO peer gateway ever
    sees it — the sender's gateway must wake every mentioned profile except
    itself. The wake carries the message content (the target cannot see the
    original). Never raises; failures are logged and skipped.
    """
    if not text:
        return []
    stripped = text.lstrip()
    # Envelopes are transport, not conversation — never scan (same guard as
    # the inbound path; quoted mentions inside an envelope re-fire storms).
    if stripped.startswith("Incoming message from ") and " follows:" in stripped[:80]:
        return []
    topic_key = _topic_key_from_source(source)
    if topic_key is None:
        return []
    try:
        from gateway.mention_aliases import load_registry

        registry = load_registry()
    except Exception:
        logger.warning("mention wake scan skipped: registry unavailable", exc_info=True)
        return []

    woken: list[str] = []
    limiter = limiter or _DEFAULT_LIMITER
    self_profile = (self_profile or "").strip().lower()
    for profile in registry.mentions(text):
        if self_profile and profile == self_profile:
            continue  # never wake yourself for your own output
        if not limiter.allow(topic_key, profile):
            continue
        if not _claim_turn_target(turn_key, profile):
            continue  # already woken this turn — interim/final double-scan
        target = _wake_target(profile, source)
        if not target:
            continue
        if _dispatch_wake(
            profile, target, text, carry_content=True
        ):
            woken.append(profile)
    return woken


def _dispatch_wake(
    profile: str,
    target: str,
    text: str,
    *,
    carry_content: bool = False,
    sender_name: Optional[str] = None,
) -> bool:
    """Deliver the mention wake via the verified ``hermes send -t`` path.

    INBOUND wakes (a human's mention) are a NO-OP: Telegram already delivered
    the message to the agent, and any payload we invent would wrap the user's
    text ("X mentioned you in this topic…") — forbidden (Evan 2026-12-02:
    "Do not wrap my messages", "Do not touch the user messages at all").

    OUTBOUND wakes (an AGENT's output, ``carry_content=True``) are the ONLY
    live wake, and they MUST carry an envelope. Telegram never delivers one
    bot's message to another bot, so the target has no other channel: without
    an envelope it cannot know WHO sent it or HOW to respond (Evan 2026-12-02:
    "your domain was agent->agent wakes and I told you that the envelope was
    needed"). The envelope names the sender and instructs the reply by mention.
    """
    sender = sender_name or (os.environ.get("USERNAME") or "gateway").strip()
    if carry_content:
        who = _reply_handle(sender)
        # Evan 2026-12-02: the reply line is a CONDITION, never a command.
        # "Reply by mentioning X in your response." read as an order, so every
        # wake drew a reply and the agents echoed each other — the same loop we
        # already fixed in `tell` ("If a reply is required, use 'tell' with
        # agent='X'."). Copy that pattern: conditional, no trailing imperative.
        # The sanitizer's relay regexes recognise this shape — change both.
        wrapped = (
            f"Incoming message from {who} follows:\n"
            "---\n"
            f"{text}\n"
            "---\n"
            f"If a reply is required, mention {who}."
        )
    else:
        # Inbound (a human's mention): NO-OP by design — Telegram already
        # delivered the message. Unreachable (fire_mention_wakes returns []).
        wrapped = ""
    # H7 twin-row family (bug 2026-10-27): the child `hermes send -t` must
    # see the live session env (platform/chat/thread) so its same-topic
    # visible-copy suppression fires — otherwise the visible copy posts into
    # the same topic and the target's gateway ingests it as a second user
    # row (one wake = two rows). Bridge the session ContextVars onto the
    # child env with the same mechanism every other subprocess uses
    # (tools/environments/local.py _inject_session_context_env).
    env = os.environ.copy()
    try:
        from tools.environments.local import _inject_session_context_env

        _inject_session_context_env(env)
    except Exception:
        pass
    # Mirror sender stamp: pin the TRUE sender explicitly. The visible-copy
    # child runs under the target profile's home (HERMES_HOME switch in
    # send_cmd._select_user_target_profile), so USERNAME there resolves to
    # the target. This var survives the chain (dispatch -> -t process ->
    # detached -u copy) and the mirror block uses it as the source label.
    env.setdefault("HERMES_SEND_MIRROR_SOURCE", sender)
    # Evan 2026-12-02: a MENTION wake never posts a visible copy.
    #
    # The target is built by _wake_target() from the SOURCE's own chat, so the
    # wake body is the agent's message the user already sees in the topic — the
    # copy is a duplicate of something on their screen. TELLS are the other
    # channel and keep their mandatory copy (HERMES_SEND_FORCE_COPY wins).
    #
    # Declared here rather than derived in send_cmd._same_topic_wake() because
    # that test can never match on this path: the outbound scan runs in a plain
    # threading.Thread (gateway/run.py), where the session ContextVars are
    # _UNSET, so _inject_session_context_env STRIPS HERMES_SESSION_* from the
    # child env and _same_topic_wake sees no topic to compare.
    env["HERMES_SEND_SKIP_COPY"] = "1"
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", wrapped],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("mention wake to %s failed to launch: %s", profile, exc)
        return False
    if run.returncode != 0:
        logger.warning(
            "mention wake to %s failed (exit %d): %s",
            profile,
            run.returncode,
            (run.stderr or run.stdout or "")[-300:],
        )
        return False
    try:
        detail = json.loads(run.stdout) if run.stdout.strip() else {}
    except json.JSONDecodeError:
        detail = {}
    if detail.get("error") or detail.get("status") == "dropped":
        logger.warning("mention wake to %s not delivered: %s", profile, detail)
        return False
    logger.info("mention wake delivered to %s (%s)", profile, target)
    return True
