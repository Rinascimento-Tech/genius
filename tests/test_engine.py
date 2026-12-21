"""Tests for GeniusEngine: idempotency, multi-device sync, privacy pause/forget, and Omnesis bridge."""

from datetime import datetime, timezone
from pathlib import Path

from genius.db import GeniusDB
from genius.engine import GeniusEngine


class FakeOmnesis:
    enabled = True

    def __init__(self) -> None:
        self.pushed: list[tuple[str, str]] = []

    def recall_memories(self, query: str, *, limit: int = 3) -> list[str]:
        return [f"Historical note matching '{query}'"]

    def push_daily_summary(self, day: str, summary: str) -> bool:
        self.pushed.append((day, summary))
        return True


def test_idempotent_ingestion_and_multi_device_context(tmp_path: Path):
    db = GeniusDB(tmp_path / "genius.db")
    omnesis = FakeOmnesis()
    engine = GeniusEngine(db, omnesis=omnesis)

    db.upsert_place(place_id="casa", name="Casa", wifi_ssid="HomeNet")
    db.upsert_service(service_id="spesa-mcp", name="Spesa", url="https://spesa.local/mcp", domains=["shopping"], places=["Casa", "Coop"])

    t1 = int(datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t2 = int(datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)

    ev = {
        "event_id": "evt-001",
        "kind": "voice_turn",
        "device_id": "pixel-9a",
        "device_kind": "mobile",
        "timestamp_ms": t1,
        "place": "Casa",
        "payload": {"user_text": "Devo fare la spesa alla Coop", "assistant_text": "Ti mancano avocado e banane."},
    }
    first = engine.ingest_events([ev], now_ms=t1)
    assert first == {"accepted": 1, "duplicates": 0, "skipped_privacy_pause": 0}

    # Replay same event_id -> deduplicated
    second = engine.ingest_events([ev], now_ms=t1 + 5000)
    assert second == {"accepted": 0, "duplicates": 1, "skipped_privacy_pause": 0}

    # Another device queries context 2 hours later -> sees earlier_day_notes + active shopping habit + Omnesis memory
    ctx = engine.get_context(current_place="Coop", query="spesa", now_ms=t2)
    assert "shopping" in ctx["active_domains"]
    assert len(ctx["earlier_day_notes"]) == 1
    assert ctx["omnesis_memories"] == ["Historical note matching 'spesa'"]
    assert [s["id"] for s in ctx["active_services"]] == ["spesa-mcp"]

    # Distill pushes summary to Omnesis
    dist = engine.distill(day="2026-12-21")
    assert dist["turns_distilled"] == 1
    assert dist["synced_to_omnesis"] is True
    assert len(omnesis.pushed) == 1


def test_privacy_pause_and_forget_day(tmp_path: Path):
    db = GeniusDB(tmp_path / "genius.db")
    engine = GeniusEngine(db)
    t0 = int(datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)

    engine.pause_learning(60, now_ms=t0)
    res = engine.ingest_events(
        [{"event_id": "e-priv", "kind": "voice_turn", "timestamp_ms": t0 + 1000, "payload": {"user_text": "Segreto"}}],
        now_ms=t0 + 1000,
    )
    assert res["skipped_privacy_pause"] == 1
    assert res["accepted"] == 0

    # Resume and record, then forget day
    engine.pause_learning(0, now_ms=t0 + 2000)
    engine.ingest_events(
        [{"event_id": "e-ok", "kind": "voice_turn", "timestamp_ms": t0 + 3000, "payload": {"user_text": "Ciao"}}],
        now_ms=t0 + 3000,
    )
    forgot = engine.forget_day("2026-12-21")
    assert forgot["deleted_events"] == 1
