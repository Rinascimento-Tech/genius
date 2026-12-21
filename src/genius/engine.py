"""GeniusEngine: orchestrates events, context snapshots, distillation, privacy, and export."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone

from .db import GeniusDB
from .omnesis import OmnesisBridge
from .places import discover_new_places, resolve_place
from .profile import (
    MAX_SCORE,
    build_profile_hints,
    decayed_score,
    detect_domains,
    is_dismissal,
    is_quiet_hours,
)
from .router import select_services

RECENT_WINDOW_MS = 45 * 60 * 1000  # 45 minutes
MAX_RECENT_TURNS = 8
MAX_EARLIER_NOTES = 4


def _now_ms() -> int:
    return int(time.time() * 1000)


def _day_for(ts_ms: int, tz_offset_minutes: int = 0) -> str:
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=tz).date().isoformat()


def _hhmm_for(ts_ms: int, tz_offset_minutes: int = 0) -> str:
    tz = timezone(timedelta(minutes=tz_offset_minutes))
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=tz).strftime("%H:%M")


class GeniusEngine:
    """Core Personal OS engine coordinating local SQLite state, optional Omnesis memory, and MCP services."""

    def __init__(self, db: GeniusDB, omnesis: OmnesisBridge | None = None) -> None:
        self.db = db
        self.omnesis = omnesis or OmnesisBridge()

    # --- Privacy controls (Incognito / Forget / Export) ---

    def is_privacy_paused(self, now_ms: int | None = None) -> bool:
        now = now_ms if now_ms is not None else _now_ms()
        until_raw = self.db.get_setting("privacy_paused_until_ms")
        if not until_raw:
            return False
        try:
            return int(until_raw) > now
        except ValueError:
            return False

    def pause_learning(self, minutes: int, now_ms: int | None = None) -> dict:
        now = now_ms if now_ms is not None else _now_ms()
        until = now + max(0, minutes) * 60 * 1000
        self.db.set_setting("privacy_paused_until_ms", str(until))
        return {"paused": minutes > 0, "paused_until_ms": until}

    def forget_day(self, day: str | None = None, *, tz_offset_minutes: int = 0) -> dict:
        target_day = day or _day_for(_now_ms(), tz_offset_minutes)
        deleted = self.db.delete_events_for_day(target_day)
        return {"day": target_day, "deleted_events": deleted}

    def export_all(self) -> dict:
        return {
            "places": self.db.list_places(),
            "services": self.db.list_services(),
            "capabilities": self.db.list_capabilities(),
            "dismissals": self.db.list_dismissals(),
            "devices": self.db.list_devices(),
            "events": self.db.list_events(limit=1000),
            "daily_summaries": self.db.list_daily_summaries(limit=365),
        }

    # --- Event ingestion (idempotent, batched) ---

    def ingest_events(
        self,
        events: list[dict],
        *,
        tz_offset_minutes: int = 0,
        now_ms: int | None = None,
    ) -> dict:
        now = now_ms if now_ms is not None else _now_ms()
        if self.is_privacy_paused(now):
            return {"accepted": 0, "duplicates": 0, "skipped_privacy_pause": len(events)}

        places = self.db.list_places()
        accepted = 0
        duplicates = 0

        for ev in events:
            if not isinstance(ev, dict):
                continue
            kind = str(ev.get("kind") or "").strip()
            if kind not in ("place_visit", "voice_turn", "dismissal", "feedback"):
                continue
            event_id = str(ev.get("event_id") or uuid.uuid4().hex)
            device_id = str(ev.get("device_id") or "unknown")
            device_kind = str(ev.get("device_kind") or "mobile")
            try:
                ts_ms = int(ev["timestamp_ms"]) if ev.get("timestamp_ms") is not None else now
            except (ValueError, TypeError):
                ts_ms = now
            day = _day_for(ts_ms, tz_offset_minutes)
            payload = dict(ev["payload"]) if isinstance(ev.get("payload"), dict) else {}

            # Sanitize numeric coordinates in place_visit payloads
            if kind == "place_visit":
                for coord_key in ("latitude", "longitude"):
                    if coord_key in payload and payload[coord_key] is not None:
                        try:
                            payload[coord_key] = float(payload[coord_key])
                        except (ValueError, TypeError):
                            payload[coord_key] = None

            place = ev.get("place")
            if not place and kind == "place_visit":
                place = resolve_place(
                    places,
                    wifi_ssid=payload.get("wifi_ssid"),
                    latitude=payload.get("latitude"),
                    longitude=payload.get("longitude"),
                )

            inserted = self.db.insert_event(
                event_id=event_id,
                kind=kind,
                device_id=device_id,
                timestamp_ms=ts_ms,
                day=day,
                place=place,
                payload=payload,
            )
            if not inserted:
                duplicates += 1
                continue

            accepted += 1
            self.db.upsert_device(device_id, kind=device_kind, last_place=place, last_seen_ms=ts_ms)
            self._apply_event_to_profile(kind, payload, place, ts_ms)

        return {"accepted": accepted, "duplicates": duplicates, "skipped_privacy_pause": 0}

    def _apply_event_to_profile(self, kind: str, payload: dict, place: str | None, ts_ms: int) -> None:
        if kind == "dismissal":
            domain = str(payload.get("domain") or "").strip().lower()
            if not domain:
                spoken = detect_domains(str(payload.get("text") or ""), place=None)
                domain = sorted(spoken)[0] if spoken else "general"
            self.db.increment_dismissal(domain, ts_ms)
            return

        if kind == "voice_turn":
            user_text = str(payload.get("user_text") or "")
            if is_dismissal(user_text):
                spoken = detect_domains(user_text, place=None)
                domain = sorted(spoken)[0] if spoken else "general"
                self.db.increment_dismissal(domain, ts_ms)
                return
            for domain in detect_domains(user_text, place=place):
                prev = self.db.get_capability(domain)
                if prev:
                    prev_ts = int(prev["last_used_ms"])
                    effective_ts = max(prev_ts, ts_ms)
                    decayed = decayed_score(float(prev["score"]), prev_ts, effective_ts)
                    new_score = min(MAX_SCORE, decayed + 1.0)
                    new_uses = int(prev["uses"]) + 1
                else:
                    effective_ts = ts_ms
                    new_score = 1.0
                    new_uses = 1
                self.db.upsert_capability(domain, round(new_score, 4), new_uses, effective_ts)

    # --- Compact context bundle for edge devices ---

    def get_context(
        self,
        *,
        current_place: str | None = None,
        wifi_ssid: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        query: str = "",
        tz_offset_minutes: int = 0,
        now_ms: int | None = None,
        include_omnesis: bool = True,
    ) -> dict:
        now = now_ms if now_ms is not None else _now_ms()
        today = _day_for(now, tz_offset_minutes)
        places = self.db.list_places()

        resolved_place = current_place
        if not resolved_place and (wifi_ssid or (latitude is not None and longitude is not None)):
            resolved_place = resolve_place(places, wifi_ssid=wifi_ssid, latitude=latitude, longitude=longitude)

        active_domains, suppressed_domains, profile_hints = build_profile_hints(
            self.db.list_capabilities(),
            self.db.list_dismissals(),
            now_ms=now,
        )

        # Split today's voice turns into recent multi-turn window vs earlier-day compact notes
        turns = self.db.list_events(kind="voice_turn", day=today, limit=60)
        cutoff = now - RECENT_WINDOW_MS
        recent_turns = [
            {
                "timestamp_ms": t["timestamp_ms"],
                "place": t["place"],
                "user_text": t["payload"].get("user_text", ""),
                "assistant_text": t["payload"].get("assistant_text", ""),
            }
            for t in turns
            if t["timestamp_ms"] >= cutoff
        ][-MAX_RECENT_TURNS:]

        earlier = [t for t in turns if t["timestamp_ms"] < cutoff][-MAX_EARLIER_NOTES:]
        earlier_day_notes = [
            f"[{_hhmm_for(t['timestamp_ms'], tz_offset_minutes)}"
            f"{' @ ' + t['place'] if t.get('place') else ''}] "
            f"User: {str(t['payload'].get('user_text', ''))[:80]} -> "
            f"Assistant: {str(t['payload'].get('assistant_text', ''))[:120]}"
            for t in earlier
        ]

        all_services = self.db.list_services(enabled_only=True)
        active_services = select_services(all_services, current_place=resolved_place, query=query)

        omnesis_memories = (
            self.omnesis.recall_memories(query, limit=3)
            if (include_omnesis and query.strip() and self.omnesis.enabled)
            else []
        )

        quiet = is_quiet_hours(now, tz_offset_minutes=tz_offset_minutes)

        return {
            "day": today,
            "current_place": resolved_place,
            "quiet_hours": quiet,
            "privacy_paused": self.is_privacy_paused(now),
            "known_places": places,
            "active_domains": active_domains,
            "suppressed_domains": suppressed_domains,
            "profile_hints": profile_hints,
            "recent_turns": recent_turns,
            "earlier_day_notes": earlier_day_notes,
            "active_services": active_services,
            "omnesis_memories": omnesis_memories,
            "devices": self.db.list_devices(),
        }

    # --- Nightly / on-demand distillation ---

    def distill(
        self,
        *,
        day: str | None = None,
        tz_offset_minutes: int = 0,
        enable_osm: bool = False,
        push_to_omnesis: bool = True,
    ) -> dict:
        target_day = day or _day_for(_now_ms(), tz_offset_minutes)

        # 1. Passive place discovery across recent visits
        visits = self.db.list_events(kind="place_visit", limit=400)
        existing_places = self.db.list_places()
        newly_discovered = discover_new_places(
            visits,
            existing_places,
            tz_offset_minutes=tz_offset_minutes,
            enable_osm=enable_osm,
        )
        for p in newly_discovered:
            self.db.upsert_place(
                place_id=p["place_id"],
                name=p["name"],
                wifi_ssid=p.get("wifi_ssid"),
                latitude=p.get("latitude"),
                longitude=p.get("longitude"),
                radius_meters=p.get("radius_meters", 120.0),
                source="auto",
            )

        # 2. Compact daily summary
        day_turns = self.db.list_events(kind="voice_turn", day=target_day, limit=100)
        summary_lines = [
            f"- {_hhmm_for(t['timestamp_ms'], tz_offset_minutes)}"
            f"{' (' + t['place'] + ')' if t.get('place') else ''}: "
            f"{str(t['payload'].get('user_text', ''))[:100]}"
            for t in day_turns
        ]
        summary = "\n".join(summary_lines) if summary_lines else ""

        synced = False
        if summary:
            if push_to_omnesis and self.omnesis.enabled:
                synced = self.omnesis.push_daily_summary(target_day, summary)
            self.db.save_daily_summary(target_day, summary, synced_to_omnesis=synced)

        return {
            "day": target_day,
            "discovered_places": newly_discovered,
            "turns_distilled": len(day_turns),
            "synced_to_omnesis": synced,
            "summary": summary,
        }
