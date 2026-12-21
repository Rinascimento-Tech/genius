"""Tests for passive place discovery, resolution, and OSM Nominatim parsing."""

from datetime import datetime, timezone

from genius.places import discover_new_places, parse_nominatim_name, resolve_place


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)


def test_discover_home_and_recurring_gps_without_duplicates():
    visits = [
        {"timestamp_ms": _ts(2026, 12, 18, 23, 15), "place": None, "payload": {"wifi_ssid": "HomeNet", "latitude": 43.7700, "longitude": 11.2500}},
        {"timestamp_ms": _ts(2026, 12, 20, 1, 10), "place": None, "payload": {"wifi_ssid": "HomeNet", "latitude": 43.7701, "longitude": 11.2501}},
        {"timestamp_ms": _ts(2026, 12, 20, 22, 45), "place": None, "payload": {"wifi_ssid": "HomeNet", "latitude": 43.7700, "longitude": 11.2500}},
        # Distinct GPS spot across 3 days
        {"timestamp_ms": _ts(2026, 12, 18, 17, 30), "place": None, "payload": {"latitude": 43.7900, "longitude": 11.2700}},
        {"timestamp_ms": _ts(2026, 12, 19, 18, 0), "place": None, "payload": {"latitude": 43.7901, "longitude": 11.2701}},
        {"timestamp_ms": _ts(2026, 12, 21, 17, 45), "place": None, "payload": {"latitude": 43.7900, "longitude": 11.2700}},
    ]
    found = discover_new_places(visits, existing_places=[], enable_osm=False)
    names = [p["name"] for p in found]
    assert "Casa" in names
    # Home GPS cluster shares HomeNet Wi-Fi so it must NOT create a duplicate auto-place for Casa
    assert len(found) == 2

    resolved = resolve_place(found, wifi_ssid='"homenet"')
    assert resolved == "Casa"


def test_parse_nominatim_name():
    assert parse_nominatim_name('{"name": "Lidl", "address": {"road": "Via Test"}}') == "Lidl"
    assert parse_nominatim_name('{"name": "", "address": {"supermarket": "Coop"}}') == "Coop"
    assert parse_nominatim_name("not-json") is None
