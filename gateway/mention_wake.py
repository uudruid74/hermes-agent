#!/usr/bin/env python3
"""Mention wake: a profile-name mention on a real message acts as a tell.

Phase 2, t_4aacbaac step 4. When inbound group/topic text names registered
profile names/aliases, fire a topic-anchored wake for each hit — reusing the
same delivery path as ``tell`` (``hermes send -t`` with an explicit
``profile:platform:chat:thread`` target), so the woken agent's session lives
in the same topic.

Guards (Evan rulings / spec):
- REAL message text only. Quoted material, observed-group context, and
  memory-injected content are data, not commands — the scan runs on
  ``event.text`` only, never on channel context/backfill.
- Never wake an agent for its own message (self-mention skip).
- Rate-limit per (topic, profile) pair so a chatty exchange cannot storm
  wakes.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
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


def fire_mention_wakes(
    event,
    *,
    self_profile: Optional[str] = None,
    limiter: Optional[MentionWakeLimiter] = None,
) -> list[str]:
    """Wake every registered profile mentioned in a real message.

    Returns the list of profiles actually woken (after self-skip and rate
    limiting). Never raises — a failure logs and is skipped so message flow
    is never broken by the wake path.
    """
    if getattr(event, "internal", False):
        return []
    # Agent wake deliveries are transport, not conversation: their envelope
    # names the sender ("Incoming message from X"), so scanning them re-wakes
    # the sender and the agents ping-pong unboundedly (2026-12-01 storm).
    if getattr(event, "wake_delivery", False):
        return []
    text = getattr(event, "text", None)
    if not text:
        return []
    # Transport is not conversation: a tell/wake envelope ("Incoming message
    # from X follows:") is never scanned — its payload quotes prior messages
    # WITH their mentions, and scanning it re-fires those mentions into an
    # exponential nest (the 2026-12-01 duplicate-tell storm). Only real
    # message text is scanned; a message that merely CONTAINS a quoted
    # envelope (e.g. Evan pasting one) still scans normally.
    if text.lstrip().startswith("Incoming message from ") and " follows:" in text[:80]:
        return []
    topic_key = _topic_key(event)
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
    if not self_profile:
        # Without an identity we cannot know which profile this gateway
        # hosts; firing anyway re-creates the per-gateway fan-out. Fail
        # quiet — the mention still reaches the agent via topic routing.
        logger.debug("mention wake skipped: gateway profile unknown")
        return []
    for profile in registry.mentions(text):
        # Exactly-once across the fleet (Evan 2026-12-01): every gateway sees
        # the same topic message, so each fires ONLY for the profile it
        # hosts. The old fire-everyone-else shape sent one copy per active
        # gateway (the duplicate tells).
        if profile != self_profile:
            continue
        if not limiter.allow(topic_key, profile):
            continue
        target = _wake_target(profile, event)
        if not target:
            continue
        try:
            if _dispatch_wake(
                profile, target, text, sender_name=_sender_name(event)
            ):
                woken.append(profile)
        except Exception:
            # The wake is best-effort: a failure must never break message
            # flow (the docstring promises "never raises"). subprocess.run is
            # wrapped inside _dispatch_wake, but a mock/misconfiguration can
            # still raise — log and continue rather than propagate.
            logger.warning("mention wake dispatch failed for %s", profile, exc_info=True)
    return woken


def fire_agent_output_mention_wakes(
    text: Optional[str],
    source,
    *,
    self_profile: Optional[str] = None,
    limiter: Optional[MentionWakeLimiter] = None,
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
        target = _wake_target(profile, source)
        if not target:
            continue
        if _dispatch_wake(profile, target, text, carry_content=True):
            woken.append(profile)
    return woken


def _reply_directive(text: str, sender: str) -> str:
    """Instruction telling a woken agent to reply by mentioning the sender.

    The wire handle is preferred (``@wintermutedaxbot``) because that is what
    the target must type; the internal profile name is the fallback. Returns
    "" when no handle is known, so the payload never names a wrong target.
    """
    handle = None
    try:
        from gateway.mention_aliases import load_registry

        handle = load_registry().handle_for(sender)
    except Exception:
        handle = None
    who = f"@{handle}" if handle else sender
    return (
        f"Reply by mentioning {who} in your response, so the sender receives "
        f"your answer in the same topic."
    )


def _sender_name(event) -> Optional[str]:
    """Display name of the human sender, for the inbound nudge text."""
    src = getattr(event, "source", None)
    return (getattr(src, "user_name", None) or "").strip() or None


def _dispatch_wake(
    profile: str,
    target: str,
    text: str,
    *,
    carry_content: bool = False,
    sender_name: Optional[str] = None,
) -> bool:
    """Deliver the mention wake via the verified ``hermes send -t`` path.

    The wake is a TURN TRIGGER, not a delivery. For INBOUND wakes (a human's
    message) the mentioned agent already receives the message through topic
    routing (Evan 2026-12-01: "Agents already get the message when mentioned,
    so don't resend it via tell"), so the payload carries NO message content —
    resending it duplicated every mentioned message across sessions and chat
    copies. The nudge names the sender so the agent knows what to look for.

    For OUTBOUND wakes (an AGENT's output, ``carry_content=True``) the target
    can NEVER see the original: Telegram's anti-loop rule never delivers one
    bot's message to another bot. The payload therefore carries the full
    message text. The envelope prefix keeps the scanner from re-firing
    mentions quoted inside it.
    """
    sender = (os.environ.get("USERNAME") or "gateway").strip()
    # Reply directive for the OUTBOUND (bot→bot) wake: the target can never
    # see the original topic message, so without an explicit instruction it
    # answers in its own session and the sender never learns the result
    # (Evan 2026-12-02: "the mention should explicitly say that the reply
    # must include a mention of the calling agent"). Wire handle, not the
    # internal profile name, because the target replies with a mention.
    reply = _reply_directive(text, sender)
    if carry_content:
        wrapped = (
            f"Incoming message from {sender} follows:\n"
            "---\n"
            f"{text}\n"
            "---\n"
            f"{reply}"
        )
    else:
        # Inbound wake (a HUMAN's mention): a turn trigger, not a delivery.
        # The agent already sees the message in the topic, so the payload
        # carries NO message content and NO mention handles (a quoted handle
        # re-fires the scan). It must name the HUMAN sender, never the agent
        # itself — the old text said "{self} mentioned you", which for a
        # self-mention read "wintermute mentioned you" ABOUT wintermute
        # (Evan 2026-12-02: "Telling you that you mentioned yourself").
        sender = (
            (sender_name or "").strip()
            or (os.environ.get("USERNAME") or "gateway").strip()
        )
        wrapped = (
            f"{sender} mentioned you in this topic. The message is already in "
            f"your context — read it there and respond if it is addressed to you."
        )
    try:
        run = subprocess.run(
            ["hermes", "send", "-t", target, "--json", wrapped],
            capture_output=True,
            text=True,
            timeout=60,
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
