"""SQLite storage layer for Genius Personal OS."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path(
    os.environ.get("GENIUS_DB_PATH", Path.home() / ".local" / "share" / "genius" / "genius.db")
)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,                 -- place_visit | voice_turn | dismissal | feedback
    device_id TEXT NOT NULL DEFAULT 'unknown',
    timestamp_ms INTEGER NOT NULL,
    day TEXT NOT NULL,                  -- YYYY-MM-DD
    place TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_day_ts ON events(day, timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events(kind, timestamp_ms);

CREATE TABLE IF NOT EXISTS places (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    wifi_ssid TEXT,
    latitude REAL,
    longitude REAL,
    radius_meters REAL NOT NULL DEFAULT 150.0,
    source TEXT NOT NULL DEFAULT 'user', -- user | auto
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS capabilities (
    domain TEXT PRIMARY KEY,
    score REAL NOT NULL DEFAULT 0.0,
    uses INTEGER NOT NULL DEFAULT 0,
    last_used_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS dismissals (
    domain TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0,
    last_dismissed_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS services (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    token TEXT,
    domains_json TEXT NOT NULL DEFAULT '[]',
    places_json TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'mobile', -- ring | mobile | desktop | robot
    last_place TEXT,
    last_seen_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_summaries (
    day TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    synced_to_omnesis INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GeniusDB:
    """Synchronous SQLite repository for Genius."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Lightweight migration for existing databases created before services.token existed
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(services)").fetchall()}
            if "token" not in cols:
                conn.execute("ALTER TABLE services ADD COLUMN token TEXT")

    # --- Settings (quiet hours, privacy pause) ---

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # --- Events (idempotent by event_id) ---

    def insert_event(
        self,
        *,
        event_id: str,
        kind: str,
        device_id: str,
        timestamp_ms: int,
        day: str,
        place: str | None,
        payload: dict,
    ) -> bool:
        """Insert event idempotently; returns True if newly inserted, False if duplicate."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO events (event_id, kind, device_id, timestamp_ms, day, place, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, kind, device_id, timestamp_ms, day, place, json.dumps(payload, ensure_ascii=False)),
            )
            return cur.rowcount > 0

    def list_events(self, *, kind: str | None = None, day: str | None = None, limit: int = 200) -> list[dict]:
        clauses: list[str] = []
        params: list = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if day:
            clauses.append("day = ?")
            params.append(day)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where} ORDER BY timestamp_ms DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def delete_events_for_day(self, day: str) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM events WHERE day = ?", (day,))
            conn.execute("DELETE FROM daily_summaries WHERE day = ?", (day,))
            return cur.rowcount

    # --- Devices ---

    def upsert_device(self, device_id: str, *, kind: str = "mobile", last_place: str | None = None, last_seen_ms: int = 0) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (device_id, kind, last_place, last_seen_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    kind = excluded.kind,
                    last_place = CASE
                        WHEN excluded.last_seen_ms >= devices.last_seen_ms AND excluded.last_place IS NOT NULL
                        THEN excluded.last_place
                        ELSE devices.last_place
                    END,
                    last_seen_ms = MAX(devices.last_seen_ms, excluded.last_seen_ms)
                """,
                (device_id, kind, last_place, last_seen_ms),
            )

    def list_devices(self) -> list[dict]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM devices ORDER BY last_seen_ms DESC").fetchall()]

    # --- Places ---

    def upsert_place(
        self,
        *,
        place_id: str,
        name: str,
        wifi_ssid: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        radius_meters: float = 150.0,
        source: str = "user",
    ) -> dict:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO places (id, name, wifi_ssid, latitude, longitude, radius_meters, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    wifi_ssid = COALESCE(excluded.wifi_ssid, places.wifi_ssid),
                    latitude = COALESCE(excluded.latitude, places.latitude),
                    longitude = COALESCE(excluded.longitude, places.longitude),
                    radius_meters = excluded.radius_meters,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (place_id, name.strip(), wifi_ssid, latitude, longitude, radius_meters, source, utc_now_iso()),
            )
            row = conn.execute("SELECT * FROM places WHERE id = ?", (place_id,)).fetchone()
            return dict(row)

    def list_places(self) -> list[dict]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM places ORDER BY source DESC, name ASC").fetchall()]

    # --- Capabilities & Dismissals ---

    def get_capability(self, domain: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM capabilities WHERE domain = ?", (domain,)).fetchone()
            return dict(row) if row else None

    def upsert_capability(self, domain: str, score: float, uses: int, last_used_ms: int) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO capabilities (domain, score, uses, last_used_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    score = excluded.score,
                    uses = excluded.uses,
                    last_used_ms = excluded.last_used_ms
                """,
                (domain, score, uses, last_used_ms),
            )

    def list_capabilities(self) -> list[dict]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM capabilities ORDER BY score DESC").fetchall()]

    def increment_dismissal(self, domain: str, timestamp_ms: int) -> int:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO dismissals (domain, count, last_dismissed_ms)
                VALUES (?, 1, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    count = dismissals.count + 1,
                    last_dismissed_ms = MAX(dismissals.last_dismissed_ms, excluded.last_dismissed_ms)
                """,
                (domain, timestamp_ms),
            )
            row = conn.execute("SELECT count FROM dismissals WHERE domain = ?", (domain,)).fetchone()
            return int(row["count"])

    def list_dismissals(self) -> dict[str, int]:
        with self.connect() as conn:
            return {r["domain"]: int(r["count"]) for r in conn.execute("SELECT domain, count FROM dismissals").fetchall()}

    # --- Services (MCP / external capabilities registry) ---

    def upsert_service(
        self,
        *,
        service_id: str,
        name: str,
        url: str,
        token: str | None = None,
        domains: list[str] | None = None,
        places: list[str] | None = None,
        enabled: bool = True,
    ) -> dict:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO services (id, name, url, token, domains_json, places_json, enabled, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    url = excluded.url,
                    token = COALESCE(excluded.token, services.token),
                    domains_json = excluded.domains_json,
                    places_json = excluded.places_json,
                    enabled = excluded.enabled,
                    updated_at = excluded.updated_at
                """,
                (
                    service_id,
                    name.strip(),
                    url.strip(),
                    token.strip() if token else None,
                    json.dumps(domains or []),
                    json.dumps(places or []),
                    1 if enabled else 0,
                    utc_now_iso(),
                ),
            )
            row = conn.execute("SELECT * FROM services WHERE id = ?", (service_id,)).fetchone()
            return self._decode_service(dict(row), include_token=False)

    def list_services(self, *, enabled_only: bool = False, include_token: bool = False) -> list[dict]:
        sql = "SELECT * FROM services WHERE enabled = 1 ORDER BY name" if enabled_only else "SELECT * FROM services ORDER BY name"
        with self.connect() as conn:
            return [self._decode_service(dict(r), include_token=include_token) for r in conn.execute(sql).fetchall()]

    @staticmethod
    def _decode_service(row: dict, *, include_token: bool = False) -> dict:
        row["domains"] = json.loads(row.pop("domains_json", "[]"))
        row["places"] = json.loads(row.pop("places_json", "[]"))
        row["enabled"] = bool(row["enabled"])
        raw_token = row.pop("token", None)
        row["has_token"] = bool(raw_token)
        if include_token:
            row["token"] = raw_token
        return row

    # --- Daily Summaries ---

    def save_daily_summary(self, day: str, summary: str, *, synced_to_omnesis: bool = False) -> dict:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_summaries (day, summary, synced_to_omnesis, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    summary = excluded.summary,
                    synced_to_omnesis = MAX(daily_summaries.synced_to_omnesis, excluded.synced_to_omnesis),
                    created_at = excluded.created_at
                """,
                (day, summary, 1 if synced_to_omnesis else 0, utc_now_iso()),
            )
            row = conn.execute("SELECT * FROM daily_summaries WHERE day = ?", (day,)).fetchone()
            return dict(row)

    def list_daily_summaries(self, limit: int = 14) -> list[dict]:
        with self.connect() as conn:
            return [
                dict(r)
                for r in conn.execute("SELECT * FROM daily_summaries ORDER BY day DESC LIMIT ?", (limit,)).fetchall()
            ]
