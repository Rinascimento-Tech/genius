"""Tests for POST /genius/turn: single-endpoint Personal OS orchestration (context + MCP + LLM)."""

import json
from pathlib import Path

import httpx

from genius.db import GeniusDB
from genius.engine import GeniusEngine
from genius.turn import run_turn


def test_run_turn_orchestrates_mcp_tool_and_records_memory(tmp_path: Path):
    db = GeniusDB(tmp_path / "turn.db")
    db.upsert_place(place_id="coop", name="Coop", latitude=43.8, longitude=11.2)
    db.upsert_service(
        service_id="spesa-mcp",
        name="Spesa",
        url="https://spesa.local/mcp",
        domains=["shopping"],
        places=["Coop"],
    )
    engine = GeniusEngine(db)

    llm_step = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://spesa.local/mcp":
            if request.method == "DELETE":
                return httpx.Response(200)
            body = json.loads(request.content.decode())
            method = body.get("method")
            if method == "initialize":
                return httpx.Response(
                    200,
                    headers={"Mcp-Session-Id": "sess-1"},
                    json={"jsonrpc": "2.0", "id": body["id"], "result": {"serverInfo": {"name": "spesa"}}},
                )
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "tools/list":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "tools": [
                                {
                                    "name": "plan_shopping_trip",
                                    "description": "Plan grocery trip",
                                    "inputSchema": {"type": "object", "properties": {}},
                                }
                            ]
                        },
                    },
                )
            if method == "tools/call":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {"content": [{"type": "text", "text": '{"voice_response":"Prendi avocado e banane."}'}]},
                    },
                )
        if str(request.url) == "https://llm.local/v1/chat/completions":
            llm_step["n"] += 1
            if llm_step["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "plan_shopping_trip", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "Prendi avocado e banane."}}]},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    res = run_turn(
        engine,
        text="Devo fare la spesa",
        device_id="pixel-9a",
        current_place="Coop",
        llm_url="https://llm.local/v1",
        llm_model="test-model",
        http_client=mock_client,
    )
    assert res["speech"] == "Prendi avocado e banane."
    assert res["place"] == "Coop"
    assert res["services_queried"] == ["spesa-mcp"]
    assert res["tools_used"] == ["plan_shopping_trip"]
    # Fast-path: voice_response skips the redundant 2nd LLM roundtrip
    assert llm_step["n"] == 1

    # Turn was recorded into Genius SQLite memory automatically
    turns = db.list_events(kind="voice_turn")
    assert len(turns) == 1
    assert turns[0]["payload"]["assistant_text"] == "Prendi avocado e banane."
