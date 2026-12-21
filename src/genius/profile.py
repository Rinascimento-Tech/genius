"""Living user profile: domain affinity with 30-day decay, dismissal brake, and quiet hours."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

ACTIVE_THRESHOLD = 0.5
MAX_SCORE = 10.0
MAX_DISMISSALS = 2
HALF_LIFE_MS = 30.0 * 24.0 * 60.0 * 60.0 * 1000.0  # 30 days

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "shopping": ["spesa", "supermercato", "coop", "lidl", "carrello", "volantin", "offert", "comprare", "cassa", "scont"],
    "home": ["luce", "luci", "tapparell", "climatizzat", "riscaldament", "termostat", "casa", "allarme", "salotto", "cucina"],
    "dining": ["cena", "pranzo", "ristorant", "pizzer", "prenot", "trattor", "osteria"],
    "work": ["riunion", "ufficio", "cliente", "fabbrica", "ordine", "fornitor", "mail", "progetto"],
    "fitness": ["palestra", "corsa", "allenament", "camminat", "nuoto", "sport"],
}

DISMISSAL_PHRASES = [
    "no grazie",
    "lascia stare",
    "non mi interessa",
    "smetti di chiedere",
    "non chiedere più",
    "non chiedere piu",
    "basta così",
    "basta cosi",
]


def decayed_score(score: float, last_used_ms: int, now_ms: int) -> float:
    if score <= 0.0 or last_used_ms <= 0:
        return 0.0
    elapsed = max(0, now_ms - last_used_ms)
    return score * math.exp(-0.693147 * elapsed / HALF_LIFE_MS)


def detect_domains(text: str, place: str | None = None) -> set[str]:
    haystack = f"{text.lower()} {(place or '').lower()}"
    return {
        domain
        for domain, keywords in DOMAIN_KEYWORDS.items()
        if any(kw in haystack for kw in keywords)
    }


def is_dismissal(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in DISMISSAL_PHRASES)


def is_quiet_hours(now_ms: int, *, start_hour: int = 22, end_hour: int = 7, tz_offset_minutes: int = 0) -> bool:
    """Return True during quiet hours (e.g. 22:00..07:00 local time) to suppress proactive interruptions."""
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    hour = datetime.fromtimestamp(now_ms / 1000.0, tz=tz).hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


def build_profile_hints(
    capabilities: list[dict],
    dismissals: dict[str, int],
    *,
    now_ms: int,
) -> tuple[list[str], list[str], list[str]]:
    """Return (active_domains, suppressed_domains, prompt_hints)."""
    suppressed = sorted(domain for domain, count in dismissals.items() if count >= MAX_DISMISSALS)
    suppressed_set = set(suppressed)

    scored = [
        (c["domain"], decayed_score(float(c["score"]), int(c["last_used_ms"]), now_ms))
        for c in capabilities
        if c["domain"] not in suppressed_set
    ]
    active = [d for d, s in sorted(scored, key=lambda x: x[1], reverse=True) if s >= ACTIVE_THRESHOLD]

    hints: list[str] = []
    if active:
        hints.append(f"Active habits: {', '.join(active[:3])}")
    if suppressed:
        hints.append(f"Do not proactively suggest: {', '.join(suppressed)}")

    return active, suppressed, hints
