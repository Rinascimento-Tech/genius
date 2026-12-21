"""HTTP API integration tests for Genius Personal OS."""

from pathlib import Path

from starlette.testclient import TestClient

from genius.api import create_app


def test_http_endpoints_end_to_end(tmp_path: Path):
    app = create_app(db_path=tmp_path / "api.db")
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Register place and service
        p = client.post("/genius/places", json={"id": "coop", "name": "Coop", "latitude": 43.8, "longitude": 11.2})
        assert p.status_code == 200
        s = client.post(
            "/genius/services",
            json={"id": "spesa-mcp", "name": "Spesa", "url": "https://spesa.local/mcp", "domains": ["shopping"], "places": ["Coop"]},
        )
        assert s.status_code == 200

        # Ingest batched events
        ev = client.post(
            "/genius/events",
            json={
                "events": [
                    {
                        "event_id": "api-1",
                        "kind": "voice_turn",
                        "device_id": "manent-ring",
                        "place": "Coop",
                        "payload": {"user_text": "Devo fare la spesa", "assistant_text": "Ok!"},
                    }
                ]
            },
        )
        assert ev.status_code == 200
        assert ev.json()["accepted"] == 1

        # Fetch context
        ctx = client.get("/genius/context", params={"place": "Coop", "query": "spesa"})
        assert ctx.status_code == 200
        data = ctx.json()
        assert data["current_place"] == "Coop"
        assert [svc["id"] for svc in data["active_services"]] == ["spesa-mcp"]

        # Export & privacy
        exp = client.get("/genius/export")
        assert exp.status_code == 200
        assert len(exp.json()["places"]) == 1

        paused = client.post("/genius/privacy/pause", json={"minutes": 30})
        assert paused.status_code == 200
        assert paused.json()["paused"] is True

        forgot = client.delete("/genius/privacy/forget")
        assert forgot.status_code == 200
        assert forgot.json()["deleted_events"] == 1

        # Malformed inputs return 400 instead of 500
        assert client.get("/genius/context", params={"lat": "not-a-float"}).status_code == 400
        assert client.post("/genius/services", json={"id": "x", "name": "X", "url": "https://x.local", "domains": "bad"}).status_code == 400

        # POST /mcp responds 200 directly without 307 redirect
        mcp_resp = client.post(
            "/mcp",
            follow_redirects=False,
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}},
            },
        )
        assert mcp_resp.status_code == 200
        assert mcp_resp.json()["result"]["serverInfo"]["name"] == "genius-os"
