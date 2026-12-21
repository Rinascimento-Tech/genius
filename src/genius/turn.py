"""Central Personal OS turn orchestrator: context + MCP tool calling + local LLM -> spoken reply."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx

from .engine import GeniusEngine

MAX_STEPS = 5
MAX_TOOL_RESULT_CHARS = 8000
INVALID_TOOL_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


class McpHttpSession:
    """Minimal Streamable HTTP MCP client (`initialize`, `tools/list`, `tools/call`, `DELETE`)."""

    def __init__(self, client: httpx.Client, url: str, token: str | None = None) -> None:
        self.client = client
        self.url = url
        self.token = token
        self.session_id: str | None = None
        self._req_id = 0

    def _headers(self) -> dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _parse_rpc_body(self, resp: httpx.Response) -> dict | None:
        ctype = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in ctype:
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if chunk:
                        try:
                            return json.loads(chunk)
                        except Exception:
                            continue
            return None
        try:
            return resp.json()
        except Exception:
            return None

    def _rpc(self, method: str, params: dict) -> dict | None:
        self._req_id += 1
        payload = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
        resp = self.client.post(self.url, headers=self._headers(), json=payload)
        if resp.status_code >= 400:
            return None
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid
        body = self._parse_rpc_body(resp)
        if not isinstance(body, dict) or "error" in body:
            return None
        return body.get("result")

    def initialize(self) -> bool:
        try:
            res = self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "genius-os", "version": "0.1.0"},
                },
            )
            if res is None:
                return False
            # Send notifications/initialized (best-effort)
            self.client.post(
                self.url,
                headers=self._headers(),
                json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            )
            return True
        except Exception:
            return False

    def list_tools(self) -> list[dict]:
        try:
            res = self._rpc("tools/list", {})
            tools = res.get("tools") if isinstance(res, dict) else None
            return tools if isinstance(tools, list) else []
        except Exception:
            return []

    def call_tool(self, name: str, arguments: dict) -> str:
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": arguments})
            if not isinstance(res, dict):
                return f"Error: tool '{name}' failed"
            content = res.get("content")
            if isinstance(content, list):
                parts = [
                    str(c.get("text", ""))
                    for c in content
                    if isinstance(c, dict) and c.get("type") == "text"
                ]
                if parts:
                    return "\n".join(parts)[:MAX_TOOL_RESULT_CHARS]
            return json.dumps(res, ensure_ascii=False)[:MAX_TOOL_RESULT_CHARS]
        except Exception as exc:
            return f"Error: {exc}"

    def close(self) -> None:
        if not self.session_id:
            return
        try:
            self.client.delete(self.url, headers=self._headers())
        except Exception:
            pass


def _build_static_system_prompt(locale: str) -> str:
    """Keep system prompt 100% static so local LLM KV-cache stays hot across turns."""
    return (
        "You are Genius, the user's local Personal OS voice assistant. "
        "The user spoke a command (so there may be minor speech-to-text errors). "
        "Call the matching MCP tool immediately without asking for confirmation for non-destructive actions. "
        "Never assume a service is unavailable based on earlier turns: always invoke the relevant tool for the current request. "
        f"Reply in 1-2 short spoken sentences in the user's language (locale {locale}), "
        "with no markdown, lists, links, or emoji."
    )


def _build_user_message(text: str, ctx: dict, local_dt: str) -> str:
    """Attach volatile per-turn context to the user message so it never busts KV-cache."""
    meta = [f"time={local_dt}"]
    if ctx.get("current_place"):
        meta.append(f"place={ctx['current_place']}")
    if ctx.get("profile_hints"):
        meta.append("profile=" + "; ".join(ctx["profile_hints"]))
    if ctx.get("omnesis_memories"):
        meta.append("memory=" + " | ".join(ctx["omnesis_memories"]))
    if ctx.get("earlier_day_notes"):
        meta.append("earlier_today=" + " | ".join(ctx["earlier_day_notes"]))
    return f"[Context: {' | '.join(meta)}]\n{text}"


def _extract_voice_response(result_text: str) -> str | None:
    """Fast-path: if an MCP tool already returns a ready-to-speak `voice_response`, use it directly."""
    try:
        parsed = json.loads(result_text)
    except Exception:
        return None
    if isinstance(parsed, dict):
        vr = parsed.get("voice_response")
        if isinstance(vr, str) and vr.strip():
            return vr.strip()
    return None


def _unique_tool_name(raw_name: str, server_idx: int, taken: set[str]) -> str:
    clean = INVALID_TOOL_CHARS.sub("_", raw_name).strip("_") or "tool"
    if clean not in taken:
        return clean
    candidate = f"s{server_idx}_{clean}"
    while candidate in taken:
        candidate += "_"
    return candidate


def _llm_endpoint(base_url: str) -> str:
    u = base_url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    return u.removesuffix("/v1") + "/v1/chat/completions"


def run_turn(
    engine: GeniusEngine,
    *,
    text: str,
    device_id: str = "unknown",
    device_kind: str = "mobile",
    locale: str = "it-IT",
    current_place: str | None = None,
    wifi_ssid: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    tz_offset_minutes: int = 0,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    http_client: httpx.Client | None = None,
) -> dict:
    """Execute one complete voice/text turn through Genius (context -> MCPs -> LLM -> memory)."""
    endpoint = _llm_endpoint(llm_url or os.environ.get("GENIUS_LLM_URL", ""))
    model = (llm_model or os.environ.get("GENIUS_LLM_MODEL", "qwen4-35b-a3b")).strip()
    api_key = (llm_api_key if llm_api_key is not None else os.environ.get("GENIUS_LLM_API_KEY", "")).strip() or None
    if not endpoint or endpoint == "/v1/chat/completions":
        raise ValueError("GENIUS_LLM_URL is not configured")

    now_ms = int(time.time() * 1000)
    ctx = engine.get_context(
        current_place=current_place,
        wifi_ssid=wifi_ssid,
        latitude=latitude,
        longitude=longitude,
        query=text,
        tz_offset_minutes=tz_offset_minutes,
        now_ms=now_ms,
    )
    resolved_place = ctx["current_place"]

    tz = timezone(timedelta(minutes=tz_offset_minutes))
    local_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=tz).strftime("%Y-%m-%dT%H:%M")

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=httpx.Timeout(45.0, connect=5.0))
    open_sessions: list[McpHttpSession] = []
    bindings: dict[str, tuple[McpHttpSession, str]] = {}
    openai_tools: list[dict] = []
    services_queried: list[str] = []
    tools_used: list[str] = []

    try:
        # 1. Connect to selected MCP services for this place + query (load tokens internally)
        token_by_id = {
            s["id"]: s.get("token") for s in engine.db.list_services(enabled_only=True, include_token=True)
        }
        for idx, svc in enumerate(ctx["active_services"], start=1):
            sess = McpHttpSession(client, svc["url"], token=token_by_id.get(svc["id"]))
            if not sess.initialize():
                continue
            open_sessions.append(sess)
            services_queried.append(svc["id"])
            for tool in sess.list_tools():
                tname = tool.get("name")
                if not tname:
                    continue
                exposed = _unique_tool_name(tname, idx, set(bindings.keys()))
                bindings[exposed] = (sess, tname)
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": exposed,
                            "description": tool.get("description", ""),
                            "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
                        },
                    }
                )

        # 2. Build multi-turn messages with static system prompt (KV-cache friendly)
        messages: list[dict] = [{"role": "system", "content": _build_static_system_prompt(locale)}]
        for turn in ctx["recent_turns"]:
            if turn.get("user_text") and turn.get("assistant_text"):
                messages.append({"role": "user", "content": turn["user_text"]})
                messages.append({"role": "assistant", "content": turn["assistant_text"]})
        messages.append({"role": "user", "content": _build_user_message(text, ctx, local_dt)})

        # 3. Tool-calling loop against local LLM
        llm_headers = {"Content-Type": "application/json"}
        if api_key:
            llm_headers["Authorization"] = f"Bearer {api_key}"

        speech = ""
        for _ in range(MAX_STEPS):
            req_body: dict = {
                "model": model,
                "messages": messages,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if openai_tools:
                req_body["tools"] = openai_tools
                req_body["tool_choice"] = "auto"

            resp = client.post(endpoint, headers=llm_headers, json=req_body)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                speech = (msg.get("content") or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )
            fast_voice_replies: list[str] = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                call_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                binding = bindings.get(call_name)
                if binding is None:
                    result_text = f"Error: unknown tool '{call_name}'"
                else:
                    sess, remote_name = binding
                    tools_used.append(remote_name)
                    result_text = sess.call_tool(remote_name, parsed_args)
                    vr = _extract_voice_response(result_text)
                    if vr:
                        fast_voice_replies.append(vr)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or uuid.uuid4().hex[:8],
                        "content": result_text,
                    }
                )

            # Fast-path: if every tool call already returned a ready-to-speak `voice_response`, skip the 2nd LLM roundtrip
            if fast_voice_replies and len(fast_voice_replies) == len(tool_calls):
                speech = " ".join(fast_voice_replies)
                break

        # 4. Record turn (+ optional passive place visit) into Genius memory
        events_to_record: list[dict] = [
            {
                "event_id": f"turn-{uuid.uuid4().hex[:12]}",
                "kind": "voice_turn",
                "device_id": device_id,
                "device_kind": device_kind,
                "timestamp_ms": now_ms,
                "place": resolved_place,
                "payload": {"user_text": text, "assistant_text": speech},
            }
        ]
        if wifi_ssid or (latitude is not None and longitude is not None):
            events_to_record.append(
                {
                    "event_id": f"visit-{uuid.uuid4().hex[:12]}",
                    "kind": "place_visit",
                    "device_id": device_id,
                    "device_kind": device_kind,
                    "timestamp_ms": now_ms,
                    "place": resolved_place,
                    "payload": {"wifi_ssid": wifi_ssid, "latitude": latitude, "longitude": longitude},
                }
            )
        engine.ingest_events(events_to_record, tz_offset_minutes=tz_offset_minutes, now_ms=now_ms)

        return {
            "speech": speech,
            "place": resolved_place,
            "services_queried": services_queried,
            "tools_used": tools_used,
        }
    finally:
        for sess in open_sessions:
            sess.close()
        if own_client:
            client.close()
