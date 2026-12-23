"""Passive place discovery (Wi-Fi Home detection, GPS clustering, optional OSM POI naming)."""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

CLUSTER_RADIUS_M = 120.0
MIN_NIGHTS_FOR_HOME = 3
MIN_DAYS_FOR_PLACE = 3
HOME_NAME = "Casa"


def clean_ssid(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().strip('"').strip()
    if not s or s.lower() == "<unknown ssid>":
        return None
    return s


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    )
    a = max(0.0, min(1.0, a))
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def resolve_place(
    places: list[dict],
    *,
    wifi_ssid: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> str | None:
    """Resolve semantic place: Wi-Fi SSID match wins, then closest GPS geofence within radius."""
    ssid = clean_ssid(wifi_ssid)
    if ssid:
        for p in places:
            if p.get("wifi_ssid") and p["wifi_ssid"].strip().lower() == ssid.lower():
                return p["name"]

    if latitude is not None and longitude is not None:
        best: tuple[float, str] | None = None
        for p in places:
            if p.get("latitude") is None or p.get("longitude") is None:
                continue
            dist = haversine_meters(latitude, longitude, float(p["latitude"]), float(p["longitude"]))
            radius = float(p.get("radius_meters") or 150.0)
            if dist <= radius and (best is None or dist < best[0]):
                best = (dist, p["name"])
        if best is not None:
            return best[1]
    return None


def parse_nominatim_name(raw_json: str) -> str | None:
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()[:48]
    address = obj.get("address")
    if isinstance(address, dict):
        for key in ("shop", "supermarket", "amenity", "leisure", "building", "office", "road"):
            val = address.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:48]
    return None


def lookup_osm_name(latitude: float, longitude: float, *, timeout_s: float = 5.0) -> str | None:
    """Polite Nominatim reverse geocode (called only in background distillation, never on hot path)."""
    params = urllib.parse.urlencode(
        {
            "format": "jsonv2",
            "lat": f"{latitude:.6f}",
            "lon": f"{longitude:.6f}",
            "zoom": "18",
            "addressdetails": "1",
        }
    )
    req = urllib.request.Request(
        f"https://nominatim.openstreetmap.org/reverse?{params}",
        headers={"User-Agent": "GeniusOS/0.1 (https://rinascimento-digitale.org)", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            return parse_nominatim_name(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def discover_new_places(
    visit_events: list[dict],
    existing_places: list[dict],
    *,
    tz_offset_minutes: int = 0,
    enable_osm: bool = False,
) -> list[dict]:
    """Cluster passive place_visit events to auto-discover Home and recurring places."""
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    discovered: list[dict] = []
    known = list(existing_places)

    # 1. Auto-detect Home from >= 3 distinct nights on the same Wi-Fi SSID
    has_home = any(p["name"].strip().lower() == HOME_NAME.lower() for p in known)
    if not has_home:
        nights_by_ssid: dict[str, set[str]] = {}
        canonical_ssid: dict[str, str] = {}
        for ev in visit_events:
            ssid = clean_ssid(ev.get("payload", {}).get("wifi_ssid"))
            if not ssid:
                continue
            dt = datetime.fromtimestamp(ev["timestamp_ms"] / 1000.0, tz=tz)
            if dt.hour >= 22 or dt.hour < 7:
                key = ssid.lower()
                canonical_ssid.setdefault(key, ssid)
                night_day = (dt.date() - timedelta(days=1)) if dt.hour < 7 else dt.date()
                nights_by_ssid.setdefault(key, set()).add(night_day.isoformat())
        best_home = max(
            ((len(days), key) for key, days in nights_by_ssid.items() if len(days) >= MIN_NIGHTS_FOR_HOME),
            default=None,
        )
        if best_home is not None:
            home = {
                "place_id": "auto-casa",
                "name": HOME_NAME,
                "wifi_ssid": canonical_ssid[best_home[1]],
                "latitude": None,
                "longitude": None,
                "radius_meters": CLUSTER_RADIUS_M,
                "source": "auto",
            }
            discovered.append(home)
            known.append(home)

    # 2. Cluster recurring GPS visits (>= 3 distinct days)
    geo_visits = [
        ev
        for ev in visit_events
        if ev.get("payload", {}).get("latitude") is not None and ev.get("payload", {}).get("longitude") is not None
    ]
    clusters: list[list[dict]] = []
    for ev in geo_visits:
        lat = float(ev["payload"]["latitude"])
        lon = float(ev["payload"]["longitude"])
        matched = None
        for cl in clusters:
            ref = cl[0]["payload"]
            if haversine_meters(lat, lon, float(ref["latitude"]), float(ref["longitude"])) <= CLUSTER_RADIUS_M:
                matched = cl
                break
        if matched is not None:
            matched.append(ev)
        else:
            clusters.append([ev])

    auto_idx = sum(1 for p in known if str(p.get("id") or p.get("place_id") or "").startswith("auto-place-")) + 1
    for cl in clusters:
        distinct_days = {
            datetime.fromtimestamp(ev["timestamp_ms"] / 1000.0, tz=tz).date().isoformat() for ev in cl
        }
        if len(distinct_days) < MIN_DAYS_FOR_PLACE:
            continue
        avg_lat = sum(float(ev["payload"]["latitude"]) for ev in cl) / len(cl)
        avg_lon = sum(float(ev["payload"]["longitude"]) for ev in cl) / len(cl)
        cl_ssids = {
            clean_ssid(ev["payload"].get("wifi_ssid")).lower()
            for ev in cl
            if clean_ssid(ev["payload"].get("wifi_ssid"))
        }
        cl_names = {ev["place"].strip().lower() for ev in cl if ev.get("place")}

        already_known = False
        for p in known:
            if p.get("wifi_ssid") and p["wifi_ssid"].strip().lower() in cl_ssids:
                already_known = True
                break
            if p["name"].strip().lower() in cl_names:
                already_known = True
                break
            if p.get("latitude") is not None and p.get("longitude") is not None:
                rad = max(CLUSTER_RADIUS_M, float(p.get("radius_meters") or CLUSTER_RADIUS_M))
                if haversine_meters(avg_lat, avg_lon, float(p["latitude"]), float(p["longitude"])) <= rad:
                    already_known = True
                    break
        if already_known:
            continue

        poi_name = lookup_osm_name(avg_lat, avg_lon) if enable_osm else None
        place = {
            "place_id": f"auto-place-{auto_idx}",
            "name": poi_name or f"Luogo abituale {auto_idx}",
            "wifi_ssid": next(iter(cl_ssids), None),
            "latitude": round(avg_lat, 6),
            "longitude": round(avg_lon, 6),
            "radius_meters": CLUSTER_RADIUS_M,
            "source": "auto",
        }
        discovered.append(place)
        known.append(place)
        auto_idx += 1

    return discovered
