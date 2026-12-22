"""Tests for POST /genius/turn: single-endpoint Personal OS orchestration (context + MCP + LLM)."""

import json
from pathlib import Path

import httpx

from genius.db import GeniusDB
from genius.engine import GeniusEngine
from genius.turn import ToolRegistryCache, _try_parse_fast_light_command, run_audio_turn, run_turn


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



def _fake_ha_tools() -> list[dict]:
    base = [
        {"name": "homeassistant__GetLiveContext", "description": "Get context", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "intent__HassTurnOn", "description": "Turn on", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "intent__HassTurnOff", "description": "Turn off", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "light__HassLightSet", "description": "Set light", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "intent_script__TurnOffAllLights", "description": "Off all", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "climate__HassClimateSetTemperature", "description": "Set temp", "inputSchema": {"type": "object", "properties": {}}},
    ]
    for i in range(10):
        base.append({"name": f"extra__Tool{i}", "description": "Extra", "inputSchema": {"type": "object", "properties": {}}})
    return base


def test_fast_path_and_tool_cache_for_home_assistant(tmp_path: Path):
    db = GeniusDB(tmp_path / "ha.db")
    db.upsert_service(
        service_id="ha-mcp",
        name="Home Assistant",
        url="https://ha.local/api/mcp",
        domains=["home"],
        places=["Casa"],
    )
    db.upsert_service(
        service_id="spesa-mcp",
        name="Spesa",
        url="https://spesa.local/mcp",
        domains=["shopping"],
        places=["Casa"],
    )
    engine = GeniusEngine(db)
    cache = ToolRegistryCache(ttl_seconds=300.0)

    counts = {"tools_list": 0, "llm": 0, "spesa": 0, "turn_off_args": None, "llm_tool_count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://spesa.local/mcp":
            counts["spesa"] += 1
            raise AssertionError("spesa-mcp should not be contacted for home light commands")
        if str(request.url) == "https://ha.local/api/mcp":
            if request.method == "DELETE":
                return httpx.Response(200)
            body = json.loads(request.content.decode())
            method = body.get("method")
            if method == "initialize":
                return httpx.Response(200, headers={"Mcp-Session-Id": "ha-1"}, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "tools/list":
                counts["tools_list"] += 1
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": _fake_ha_tools()}})
            if method == "tools/call":
                tname = body["params"]["name"]
                if tname == "homeassistant__GetLiveContext":
                    return httpx.Response(
                        200,
                        json={
                            "jsonrpc": "2.0",
                            "id": body["id"],
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": '{"result": "- names: Office-Light\\n  areas: ufficio\\n- names: Living\\n  areas: salotto"}',
                                    }
                                ]
                            },
                        },
                    )
                if tname == "intent__HassTurnOff":
                    counts["turn_off_args"] = body["params"]["arguments"]
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"success": true}'}]}},
                    )
                if tname == "light__HassLightSet":
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"success": true}'}]}},
                    )
        if str(request.url) == "https://llm.local/v1/chat/completions":
            counts["llm"] += 1
            body = json.loads(request.content.decode())
            counts["llm_tool_count"] = len(body.get("tools") or [])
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
                                        "id": "call_light",
                                        "type": "function",
                                        "function": {
                                            "name": "light__HassLightSet",
                                            "arguments": '{"area":"salotto","brightness":30}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    # 1. Unambiguous light command -> zero-LLM fast-path!
    res1 = run_turn(
        engine,
        text="Spegni la luce in ufficio per favore",
        current_place="Casa",
        llm_url="https://llm.local/v1",
        llm_model="test-model",
        http_client=client,
        tool_cache=cache,
    )
    assert res1["fast_path"] is True
    assert res1["speech"] == "Ho spento la luce in ufficio."
    assert res1["tools_used"] == ["intent__HassTurnOff"]
    assert counts["turn_off_args"] == {"area": "ufficio", "domain": ["light"]}
    assert counts["llm"] == 0
    assert counts["spesa"] == 0
    assert counts["tools_list"] == 1

    # 2. Complex light command -> uses cached tools (0 tools/list), pruned to 5 tools, skips 2nd LLM roundtrip!
    res2 = run_turn(
        engine,
        text="Metti la luce in salotto al 30 percento",
        current_place="Casa",
        llm_url="https://llm.local/v1",
        llm_model="test-model",
        http_client=client,
        tool_cache=cache,
    )
    assert res2["fast_path"] is False
    assert res2["speech"] == "Fatto, ho regolato la luce in salotto."
    assert counts["tools_list"] == 1  # served from cache!
    assert counts["llm"] == 1  # only 1 LLM roundtrip (post-action fast-path skipped the 2nd!)
    assert counts["llm_tool_count"] == 5  # pruned from 16 tools to HA_LIGHT_SWITCH_TOOLS



def test_run_audio_turn_transcribes_and_executes_fast_path(tmp_path: Path):
    db = GeniusDB(tmp_path / "audio_turn.db")
    db.upsert_service(
        service_id="ha-mcp",
        name="Home Assistant",
        url="https://ha.local/api/mcp",
        domains=["home"],
        places=["Casa"],
    )
    engine = GeniusEngine(db)
    cache = ToolRegistryCache(ttl_seconds=300.0)
    stt_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "http://whisper.local:8080/v1/audio/transcriptions":
            stt_calls["n"] += 1
            return httpx.Response(200, json={"text": "Spegni la luce in ufficio."})
        if str(request.url) == "https://ha.local/api/mcp":
            if request.method == "DELETE":
                return httpx.Response(200)
            body = json.loads(request.content.decode())
            method = body.get("method")
            if method == "initialize":
                return httpx.Response(200, headers={"Mcp-Session-Id": "ha-2"}, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "tools/list":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": _fake_ha_tools()}})
            if method == "tools/call":
                tname = body["params"]["name"]
                if tname == "homeassistant__GetLiveContext":
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"result": "- names: Office\\n  areas: ufficio"}'}]}},
                    )
                if tname == "intent__HassTurnOff":
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"success": true}'}]}},
                    )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = run_audio_turn(
        engine,
        audio_bytes=b"RIFF\x00\x00\x00\x00WAVE",
        current_place="Casa",
        stt_url="http://whisper.local:8080",
        llm_url="https://llm.local/v1",
        http_client=client,
        tool_cache=cache,
    )
    assert stt_calls["n"] == 1
    assert res["text"] == "Spegni la luce in ufficio."
    assert res["speech"] == "Ho spento la luce in ufficio."
    assert res["fast_path"] is True
    assert "timing_ms" in res and res["timing_ms"]["total"] >= 0


def test_fast_light_command_italian_articulated_prepositions():
    areas = ["ufficio", "cucina", "studio", "ingresso", "bagno", "camera da letto"]
    tools = {"intent__HassTurnOff", "intent__HassTurnOn"}

    cases = [
        ("spegni la luce dell'ufficio", "intent__HassTurnOff", "ufficio"),
        ("Spegni le luci dell’ufficio.", "intent__HassTurnOff", "ufficio"),
        ("accendi la luce della cucina", "intent__HassTurnOn", "cucina"),
        ("spegni la luce nello studio", "intent__HassTurnOff", "studio"),
        ("accendi la luce nell'ingresso", "intent__HassTurnOn", "ingresso"),
        ("spegni le luci all'ingresso", "intent__HassTurnOff", "ingresso"),
        ("spegni la luce del bagno", "intent__HassTurnOff", "bagno"),
        ("spegni la luce nella camera da letto", "intent__HassTurnOff", "camera da letto"),
        ("accendi la luce in ufficio", "intent__HassTurnOn", "ufficio"),
    ]
    for phrase, expected_tool, expected_area in cases:
        parsed = _try_parse_fast_light_command(phrase, areas, tools)
        assert parsed is not None, f"Failed to parse: {phrase!r}"
        tool_name, args, _reply = parsed
        assert tool_name == expected_tool
        assert args == {"area": expected_area, "domain": ["light"]}


def test_recent_turns_stay_in_user_context_not_toolless_assistant_history(tmp_path: Path):
    db = GeniusDB(tmp_path / "history.db")
    db.upsert_service(
        service_id="ha-mcp",
        name="Home Assistant",
        url="https://ha.local/api/mcp",
        domains=["home"],
        places=["Casa"],
    )
    engine = GeniusEngine(db)
    # Seed a prior fast-path turn (no tool calls stored in history)
    engine.ingest_events(
        [
            {
                "event_id": "turn-prev",
                "kind": "voice_turn",
                "device_id": "manent-android",
                "place": "Casa",
                "payload": {
                    "user_text": "spegni la luce in ufficio",
                    "assistant_text": "Ho spento la luce in ufficio.",
                },
            }
        ]
    )

    seen_messages: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://ha.local/api/mcp":
            if request.method == "DELETE":
                return httpx.Response(200)
            body = json.loads(request.content.decode())
            method = body.get("method")
            if method == "initialize":
                return httpx.Response(200, headers={"Mcp-Session-Id": "ha-3"}, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "tools/list":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": _fake_ha_tools()}})
            if method == "tools/call":
                tname = body["params"]["name"]
                if tname == "homeassistant__GetLiveContext":
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"result": "- names: Living\\n  areas: salotto"}'}]}},
                    )
                if tname == "light__HassLightSet":
                    return httpx.Response(
                        200,
                        json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": '{"success": true}'}]}},
                    )
        if str(request.url) == "https://llm.local/v1/chat/completions":
            body = json.loads(request.content.decode())
            seen_messages.extend(body["messages"])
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
                                        "function": {
                                            "name": "light__HassLightSet",
                                            "arguments": '{"area":"salotto","brightness":50}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = run_turn(
        engine,
        text="Metti la luce in salotto al 50 percento",
        current_place="Casa",
        llm_url="https://llm.local/v1",
        llm_model="test-model",
        http_client=client,
    )
    assert res["tools_used"] == ["light__HassLightSet"]
    assert [m["role"] for m in seen_messages] == ["system", "user"]
    assert "recent_turns=" in seen_messages[1]["content"]
    assert "Ho spento la luce in ufficio." in seen_messages[1]["content"]
