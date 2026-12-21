"""Tests for living profile decay, quiet hours, and capability routing."""

from datetime import datetime, timezone

from genius.profile import build_profile_hints, decayed_score, is_quiet_hours
from genius.router import select_services


def test_profile_decay_and_suppression():
    day0 = 1_700_000_000_000
    day45 = day0 + 45 * 24 * 60 * 60 * 1000
    assert decayed_score(1.0, day0, day45) < 0.5

    caps = [
        {"domain": "shopping", "score": 3.0, "last_used_ms": day0},
        {"domain": "dining", "score": 2.0, "last_used_ms": day0},
    ]
    active, suppressed, hints = build_profile_hints(caps, {"dining": 2}, now_ms=day0)
    assert active == ["shopping"]
    assert suppressed == ["dining"]
    assert any("Do not proactively suggest: dining" in h for h in hints)


def test_quiet_hours():
    late = int(datetime(2026, 12, 21, 23, 0, tzinfo=timezone.utc).timestamp() * 1000)
    noon = int(datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert is_quiet_hours(late) is True
    assert is_quiet_hours(noon) is False


def test_capability_router_place_and_intent_wakeup():
    services = [
        {"id": "ha-mcp", "name": "Home Assistant", "url": "https://ha.local/mcp", "places": ["Casa"], "domains": ["home"], "enabled": True},
        {"id": "spesa-mcp", "name": "Spesa", "url": "https://spesa.local/mcp", "places": ["Casa", "Coop", "Lidl"], "domains": ["shopping"], "enabled": True},
    ]
    at_coop = select_services(services, current_place="Coop", query="Cosa manca?")
    assert [s["id"] for s in at_coop] == ["spesa-mcp"]

    wake_home = select_services(services, current_place="Coop", query="Spegni la luce in cucina")
    assert [s["id"] for s in wake_home] == ["ha-mcp", "spesa-mcp"]

    at_office = select_services(services, current_place="Ufficio", query="Spegni la luce")
    assert [s["id"] for s in at_office] == ["ha-mcp"]
