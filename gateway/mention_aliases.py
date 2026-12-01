#!/usr/bin/env python3
"""Agent mention / alias translation registry.

Canonical names are Hermes profile names. Wire handles are platform-specific
(Telegram bot usernames). All fleet-facing records — session-DB transcripts,
tells, agent context — store canonical profile names, never wire handles
(Evan 2026-12-01: "This is the format that should be recorded in the session
database, local names, not telegram names"). Translation to wire form happens
only at the transport boundary.

The registry is config-driven: gateway config ``agents.aliases`` maps a wire
handle (with or without a leading ``@``) to a profile name. Built-in defaults
ship for the known fleet so the feature works out of the box; config entries
override defaults. Every profile value is validated against the installed
profile list at load time; invalid entries are logged and dropped, never
silently accepted (the dispatcher's unknown-assignee dead-end class).

Matching is case-insensitive on word boundaries over REGISTERED names only —
never fuzzy prose matching. Unknown handles and unregistered words pass
through untouched.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

# Built-in defaults for the known fleet (handle → profile). Config entries in
# ``agents.aliases`` override these per handle. Validation drops any entry
# whose profile is not installed, so a stale default is harmless.
_BUILTIN_ALIASES: dict[str, str] = {
    "clearview_hermes_bot": "gopher",
    "wintermutedaxbot": "wintermute",
    "zephyrdaxbot": "zephyr",
    "neodaxbot": "neo",
}


def _norm_handle(handle: str) -> str:
    """Normalize a wire handle to its canonical lowercase, '@'-less form."""
    return handle.strip().lstrip("@").lower()


def _profile_names() -> Optional[frozenset[str]]:
    """Installed profile names, or None when enumeration fails.

    None tells callers to skip validation (the installed set is unknown,
    dropping every alias on an enumeration hiccup would silently disable the
    feature). Empty-but-successful enumeration returns the empty set.
    """
    try:
        from hermes_cli.profiles import list_profiles

        names = {p.name for p in list_profiles()}
        # Empty enumeration is ambiguous (scratch home, misconfig) — treat it
        # like unknown so validation is skipped rather than dropping every
        # alias. Validation only applies to a known, non-empty profile set.
        return frozenset(names) if names else None
    except Exception:  # pragma: no cover - import/env failure fallback
        logger.warning("could not enumerate profiles; alias validation skipped", exc_info=True)
        return None


def _escape_regex(token: str) -> str:
    return re.escape(token)


@dataclass
class AliasRegistry:
    """Read-only translation table between wire handles and profile names.

    Build via :meth:`from_config` (gateway config + built-ins, validated
    against installed profiles) or directly for tests with explicit maps.
    Instances are immutable after construction: translation is a pure
    function of the text — safe for concurrent gateway use.
    """

    handle_to_profile: dict[str, str] = field(default_factory=dict)
    profile_to_handle: dict[str, str] = field(default_factory=dict)
    profiles: frozenset[str] = field(default_factory=frozenset)

    _canonical_re: Optional[re.Pattern] = field(default=None, init=False, repr=False)
    _platform_re: Optional[re.Pattern] = field(default=None, init=False, repr=False)
    _mention_re: Optional[re.Pattern] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Normalize handles; drop empty and non-string junk.
        cleaned: dict[str, str] = {}
        for handle, prof in self.handle_to_profile.items():
            norm = _norm_handle(str(handle))
            if not norm or not prof:
                continue
            cleaned[norm] = str(prof)
        self.handle_to_profile = cleaned
        self.profile_to_handle = {
            str(prof): norm for norm, prof in cleaned.items() if prof
        }
        self.profiles = frozenset(self.profiles) or frozenset(self.profile_to_handle.values())
        self._canonical_re = self._build_canonical_re()
        self._platform_re = self._build_platform_re()
        self._mention_re = self._build_mention_re()

    # -- construction --------------------------------------------------

    @classmethod
    def from_config(cls, config: Optional[object] = None) -> "AliasRegistry":
        """Build the registry from gateway config + built-ins.

        ``config`` may be a GatewayConfig-like object with an
        ``agent_aliases`` dict, a plain mapping of handle → profile, or None
        (loads the live gateway config). Entries are validated against the
        installed profile list; invalid entries are logged and dropped.
        """
        raw: Mapping[str, str] = {}
        if config is None:
            try:
                from gateway.config import load_gateway_config

                loaded = load_gateway_config()
                raw = getattr(loaded, "agent_aliases", {}) or {}
            except Exception:
                logger.warning("could not load gateway config; using built-in aliases", exc_info=True)
        elif hasattr(config, "agent_aliases"):
            raw = getattr(config, "agent_aliases") or {}
        elif isinstance(config, Mapping):
            raw = config
        else:
            raw = {}

        merged: dict[str, str] = dict(_BUILTIN_ALIASES)
        for handle, prof in raw.items():
            merged[_norm_handle(str(handle))] = str(prof)

        installed = _profile_names()
        validated: dict[str, str] = {}
        for handle, prof in merged.items():
            if not handle or not prof:
                continue
            if installed is not None and prof.lower() not in {p.lower() for p in installed}:
                logger.warning(
                    "alias %s → %s dropped: profile not installed", handle, prof
                )
                continue
            validated[handle] = prof.lower()
        profile_set = (
            frozenset({p.lower() for p in installed})
            if installed is not None
            else frozenset(validated.values())
        )
        return cls(handle_to_profile=validated, profiles=profile_set)

    # -- matching -------------------------------------------------------

    def _build_canonical_re(self) -> Optional[re.Pattern]:
        # Wire handles resolve to canonical profile names whether or not they
        # carry '@' (the session DB records LOCAL names, never telegram
        # names — Evan 2026-12-01). The '@' is preserved so mention-ness
        # survives translation. Plain profile names match trivially (they are
        # already local) and are never rewritten to handles.
        tokens = sorted(
            set(self.handle_to_profile) | set(self.profiles),
            key=len,
            reverse=True,
        )
        if not tokens:
            return None
        alt = "|".join(_escape_regex(t) for t in tokens)
        return re.compile(rf"(?<![\w@])(@?)({alt})(?!\w)", re.IGNORECASE)

    def _build_platform_re(self) -> Optional[re.Pattern]:
        # Wire form: ONLY '@'-mentions translate to '@<handle>'. A bare name
        # ('Neo committed the fix') is naming, not mentioning, and must never
        # become a live mention on the wire (Evan 2026-12-01: "A mention
        # requires an '@' symbol").
        profiles = sorted(self.profile_to_handle, key=len, reverse=True)
        if not profiles:
            return None
        alt = "|".join(_escape_regex(p) for p in profiles)
        return re.compile(rf"(?<![\w@])@({alt})(?!\w)", re.IGNORECASE)

    def _build_mention_re(self) -> Optional[re.Pattern]:
        """Registered profiles MENTIONED in canonical text (leading '@').

        A mention requires the '@' symbol (Evan 2026-12-01): "A tell response
        does not *mention* the agent. It *names* the agent. There is no @ and
        so no wake event." Plain names in prose are naming and must never
        fire a wake.
        """
        profiles = sorted(self.profiles, key=len, reverse=True)
        if not profiles:
            return None
        alt = "|".join(_escape_regex(p) for p in profiles)
        return re.compile(rf"(?<![\w@])@({alt})(?!\w)", re.IGNORECASE)

    # -- translation ----------------------------------------------------

    def to_canonical(self, text: str) -> str:
        """Resolve wire handles → canonical profile names in ``text``.

        Every registered handle becomes its LOCAL profile name so the session
        DB never stores telegram names (Evan 2026-12-01). The '@' prefix is
        preserved: '@Clearview_hermes_bot' → '@gopher' (a mention),
        'Clearview_hermes_bot' → 'gopher' (naming). Plain profile names pass
        through unchanged. Anything unregistered passes through untouched.
        """
        if not text or self._canonical_re is None:
            return text

        def _repl(m: re.Match) -> str:
            at, token = m.group(1), m.group(2).lower()
            prof = self.handle_to_profile.get(token)
            if prof:
                return f"{at}{prof}"
            if token in self.profiles:
                return f"{at}{token}"
            return m.group(0)

        return self._canonical_re.sub(_repl, text)

    def to_platform(self, text: str) -> str:
        """Translate canonical '@profile' mentions → wire '@<handle>'.

        Mention → mention, at the transport boundary only. Bare names stay
        bare: only an '@'-mention is a mention (Evan 2026-12-01).
        """
        if not text or self._platform_re is None:
            return text

        def _repl(m: re.Match) -> str:
            prof = m.group(1).lower()
            handle = self.profile_to_handle.get(prof)
            return f"@{handle}" if handle else m.group(0)

        return self._platform_re.sub(_repl, text)

    def mentions(self, text: str) -> list[str]:
        """Profiles genuinely MENTIONED in ``text`` (i.e. with '@').

        Deterministic order: first-mention order, deduplicated. Used by the
        mention-wake scanner and listen-prompt validation.
        """
        if not text:
            return []
        canonical = self.to_canonical(text)
        seen: list[str] = []
        if self._mention_re is not None:
            for m in self._mention_re.finditer(canonical):
                prof = m.group(1).lower()
                if prof not in seen:
                    seen.append(prof)
        return seen

    def is_registered_profile(self, name: str) -> bool:
        return name.strip().lower() in self.profiles

    def handle_for(self, profile: str) -> Optional[str]:
        return self.profile_to_handle.get(profile.strip().lower())


def load_registry() -> AliasRegistry:
    """Lazily loaded process-wide default registry.

    Gateway config only changes across restarts, so the default registry is
    built once per process and reused. Tests build explicit instances via
    ``AliasRegistry`` / ``AliasRegistry.from_config`` and never hit this.
    """
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = AliasRegistry.from_config()
    return _DEFAULT_REGISTRY


_DEFAULT_REGISTRY: Optional[AliasRegistry] = None


def to_platform_wire(text: str) -> str:
    """Translate profile names → wire handles for the transport boundary.

    Intended for send funnels only — session records and mirrors keep
    canonical text. Never raises: a translation failure logs and returns the
    text unchanged, so wire output never breaks because of a registry hiccup.
    """
    if not text:
        return text
    try:
        return load_registry().to_platform(text)
    except Exception:
        logger.warning("outbound mention translation failed; sending canonical text", exc_info=True)
        return text
