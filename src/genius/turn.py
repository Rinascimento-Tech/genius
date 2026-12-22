"""Central Personal OS turn orchestrator: context + MCP cache/routing + fast-paths + local LLM."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx

from .engine import GeniusEngine
from .profile import detect_domains
from .router import infer_service_domains

MAX_STEPS = 5
MAX_TOOL_RESULT_CHARS = 8000
DEFAULT_TOOL_CACHE_TTL_S = 300.0
LARGE_SERVICE_TOOL_THRESHOLD = 12
INVALID_TOOL_CHARS = re.compile(r"[^a-zA-Z0-9_-]")

# Fixed KV-cache-friendly tool profiles for large smart-home MCP servers (e.g. Home Assistant).
HA_LIGHT_SWITCH_TOOLS = frozenset(
    {
        "intent__HassTurnOn",
        "intent__HassTurnOff",
        "light__HassLightSet",
        "homeassistant__GetLiveContext",
        "intent_script__TurnOffAllLights",
    }
)
HA_CLIMATE_TOOLS = frozenset(
    {
        "climate__HassClimateSetTemperature",
        "climate__HassClimateGetTemperature",
        "intent__HassTurnOn",
        "intent__HassTurnOff",
        "homeassistant__GetLiveContext",
    }
)
HA_COVER_MEDIA_TOOLS = frozenset(
    {
        "intent__HassTurnOn",
        "intent__HassTurnOff",
        "cover__HassSetPosition",
        "media_player__HassMediaPause",
        "media_player__HassMediaUnpause",
        "media_player__HassMediaNext",
        "media_player__HassMediaPrevious",
        "media_player__HassMediaSearchAndPlay",
        "media_player__HassSetVolume",
        "homeassistant__GetLiveContext",
    }
)

_LIGHT_KW = re.compile(
    r"\b(luc[ei]|lampad\w*|led|faretto|faretti|luminosit\w*|light\w*|lamp\w*)\b",
    re.IGNORECASE,
)
_CLIMATE_KW = re.compile(
    r"\b(temperatur\w*|termostat\w*|riscaldament\w*|condizionator\w*|caldo|freddo|gradi|clima\w*|climate)\b",
    re.IGNORECASE,
)
_COVER_MEDIA_KW = re.compile(
    r"\b(tapparell\w*|tend[ae]|persian\w*|serrand\w*|music\w*|volum\w*|pausa|play|tv|televisor\w*|spotify|cover|media)\b",
    re.IGNORECASE,
)
_COMPLEX_CLAUSE_RE = re.compile(
    r"(,|%|\b(?:e|tranne|eccetto|esclus\w*|quando|se|dopo|tra|fra|tutte|tutti|al|percento|ross\w*|blu|verd\w*|giall\w*|bianc\w*|soffus\w*|più|meno)\b)",
    re.IGNORECASE,
)
_FAST_LIGHT_CMD_RE = re.compile(
    r"^(?:(?:ehi|hey|ok|ciao|genius|per\s+favore|per\s+piacere|puoi|potresti|mi)\s+)*"
    r"(spegni|accendi)\s+"
    r"(?:la\s+|le\s+|il\s+|lo\s+|i\s+|gli\s+)?"
    r"(luce|luci)\s+"
    r"(?:(?:dell|nell|all)['’]\s*|(?:nella|nello|nelle|negli|della|dello|delle|degli|alla|allo|alle|agli|nel|nei|del|dei|in|di|al|ai|a)\s+)"
    r"([a-zA-ZàèéìòùÀÈÉÌÒÙ0-9\s'-]+?)"
    r"(?:\s+(?:per\s+favore|per\s+piacere|grazie))?[.!?]*$",
    re.IGNORECASE,
)


@dataclass
class _CachedServiceEntry:
    url: str
    token: str | None
    tools: list[dict]
    areas: list[str] = field(default_factory=list)
    fetched_at: float = 0.0


class ToolRegistryCache:
    """Thread-safe in-memory cache of MCP tool schemas and Home Assistant areas."""

    def __init__(self, ttl_seconds: float = DEFAULT_TOOL_CACHE_TTL_S) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries: dict[str, _CachedServiceEntry] = {}

    def invalidate(self, service_id: str | None = None) -> None:
        with self._lock:
            if service_id is None:
                self._entries.clear()
            else:
                self._entries.pop(service_id, None)

    def get(self, service_id: str, url: str, token: str | None) -> _CachedServiceEntry | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(service_id)
            if (
                entry is not None
                and entry.url == url
                and entry.token == token
                and (now - entry.fetched_at) < self.ttl_seconds
            ):
                return entry
            return None

    def put(self, service_id: str, url: str, token: str | None, tools: list[dict], areas: list[str]) -> _CachedServiceEntry:
        entry = _CachedServiceEntry(
            url=url,
            token=token,
            tools=list(tools),
            areas=list(areas),
            fetched_at=time.monotonic(),
        )
        with self._lock:
            self._entries[service_id] = entry
        return entry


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
                    text = "\n".join(parts)[:MAX_TOOL_RESULT_CHARS]
                    if res.get("isError"):
                        return f"Error: {text}"
                    return text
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


def _extract_areas_from_live_context(raw_text: str) -> list[str]:
    """Parse unique area names from Home Assistant `GetLiveContext` output."""
    text = raw_text
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("result"), str):
            text = parsed["result"]
    except Exception:
        pass
    areas: set[str] = set()
    for line in text.splitlines():
        m = re.match(r"^\s*areas:\s*(.+)$", line)
        if not m:
            continue
        for part in m.group(1).split(","):
            cleaned = part.strip().strip("'\"")
            if cleaned:
                areas.add(cleaned)
    return sorted(areas, key=str.lower)


def _filter_services_for_query(active_services: list[dict], text: str) -> list[dict]:
    """Narrow active services to the spoken domain when the user's intent is clear."""
    if len(active_services) <= 1 or not text.strip():
        return active_services
    spoken = set(detect_domains(text, place=None))
    if _LIGHT_KW.search(text) or _CLIMATE_KW.search(text) or _COVER_MEDIA_KW.search(text):
        spoken.add("home")
    if not spoken:
        return active_services
    matched = [
        svc
        for svc in active_services
        if not infer_service_domains(svc) or (spoken & infer_service_domains(svc))
    ]
    return matched or active_services


def _select_tools_for_query(tools: list[dict], text: str) -> list[dict]:
    """Prune large MCP toolsets into fixed KV-cache-friendly profiles matching the query."""
    if len(tools) <= LARGE_SERVICE_TOOL_THRESHOLD:
        return tools
    tool_names = {t.get("name", "") for t in tools}
    if not (tool_names & HA_LIGHT_SWITCH_TOOLS):
        return tools

    has_light = bool(_LIGHT_KW.search(text))
    has_climate = bool(_CLIMATE_KW.search(text))
    has_cover_media = bool(_COVER_MEDIA_KW.search(text))

    profile: frozenset[str] | None = None
    if has_light and not has_climate and not has_cover_media:
        profile = HA_LIGHT_SWITCH_TOOLS
    elif has_climate and not has_light and not has_cover_media:
        profile = HA_CLIMATE_TOOLS
    elif has_cover_media and not has_light and not has_climate:
        profile = HA_COVER_MEDIA_TOOLS

    if profile is None:
        return tools
    filtered = [t for t in tools if t.get("name") in profile]
    return filtered or tools


def _match_known_area(spoken_room: str, known_areas: list[str]) -> str | None:
    """Require an exact case-insensitive match to a known Home Assistant area (never guess)."""
    target = re.sub(r"\s+", " ", spoken_room.strip().lower())
    if not target or not known_areas:
        return None
    for area in known_areas:
        if area.lower() == target:
            return area
    return None


def _try_parse_fast_light_command(
    text: str,
    known_areas: list[str],
    available_tool_names: set[str],
) -> tuple[str, dict, str] | None:
    """Detect unambiguous single-room light on/off commands for <300ms zero-LLM execution."""
    stripped = text.strip()
    if not stripped or _COMPLEX_CLAUSE_RE.search(stripped):
        return None
    m = _FAST_LIGHT_CMD_RE.match(stripped)
    if not m:
        return None
    verb = m.group(1).lower()
    room_raw = m.group(3)
    area = _match_known_area(room_raw, known_areas)
    if not area:
        return None
    if verb == "spegni" and "intent__HassTurnOff" in available_tool_names:
        return (
            "intent__HassTurnOff",
            {"area": area, "domain": ["light"]},
            f"Ho spento la luce in {area}.",
        )
    if verb == "accendi" and "intent__HassTurnOn" in available_tool_names:
        return (
            "intent__HassTurnOn",
            {"area": area, "domain": ["light"]},
            f"Ho acceso la luce in {area}.",
        )
    return None


def _is_ha_action_success(result_text: str) -> bool:
    """Return True if a Home Assistant MCP action result confirms success without errors."""
    if not result_text or result_text.startswith("Error:"):
        return False
    try:
        parsed = json.loads(result_text)
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    if parsed.get("error") or parsed.get("isError"):
        return False
    if parsed.get("success") is True:
        return True
    if parsed.get("response_type") == "action_done":
        data = parsed.get("data")
        if isinstance(data, dict):
            if data.get("failed"):
                return False
            if "success" in data and not data.get("success"):
                return False
        return True
    return False


def _extract_fast_reply(remote_name: str, parsed_args: dict, result_text: str, locale: str) -> str | None:
    """Fast-path: skip the 2nd LLM roundtrip when a tool already gives a clear spoken outcome."""
    # 1. Explicit `voice_response` (e.g. spesa-mcp)
    try:
        parsed = json.loads(result_text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        vr = parsed.get("voice_response")
        if isinstance(vr, str) and vr.strip():
            return vr.strip()

    # 2. Home Assistant action tools that succeeded
    if remote_name in ("intent__HassTurnOff", "intent__HassTurnOn", "light__HassLightSet", "intent_script__TurnOffAllLights"):
        if not _is_ha_action_success(result_text):
            return None
        is_it = locale.lower().startswith("it")
        name_arg = str(parsed_args.get("name") or "").strip()
        area_arg = str(parsed_args.get("area") or "").strip()
        if remote_name == "intent_script__TurnOffAllLights":
            return "Ho spento tutte le luci." if is_it else "Turned off all lights."
        if remote_name == "intent__HassTurnOff":
            if is_it:
                if name_arg:
                    return f"Ho spento {name_arg}."
                if area_arg:
                    return f"Ho spento in {area_arg}."
                return "Spento."
            target = name_arg or area_arg
            return f"Turned off {target}." if target else "Turned off."
        if remote_name == "intent__HassTurnOn":
            if is_it:
                if name_arg:
                    return f"Ho acceso {name_arg}."
                if area_arg:
                    return f"Ho acceso in {area_arg}."
                return "Acceso."
            target = name_arg or area_arg
            return f"Turned on {target}." if target else "Turned on."
        if remote_name == "light__HassLightSet":
            target = name_arg or area_arg
            if is_it:
                return f"Fatto, ho regolato la luce in {area_arg}." if area_arg else (f"Fatto, ho regolato {name_arg}." if name_arg else "Fatto.")
            return f"Done, adjusted {target}." if target else "Done."
    return None


def _build_static_system_prompt(locale: str) -> str:
    """Keep system prompt 100% static so local LLM KV-cache stays hot across turns."""
    return (
        "You are Genius, the user's local Personal OS voice assistant. "
        "The user spoke a command (so there may be minor speech-to-text errors). "
        "Call the matching MCP tool immediately without asking for confirmation for non-destructive actions. "
        "Never assume a service is unavailable based on earlier turns: always invoke the relevant tool for the current request. "
        "Never claim you performed an action (like turning a light or device on/off) unless you actually called the corresponding tool in this turn and it succeeded. "
        f"Reply in 1-2 short spoken sentences in the user's language (locale {locale}), "
        "with no markdown, lists, links, or emoji."
    )


def _build_user_message(text: str, ctx: dict, local_dt: str, known_areas: list[str] | None = None) -> str:
    """Attach volatile per-turn context to the user message so it never busts KV-cache."""
    meta = [f"time={local_dt}"]
    if ctx.get("current_place"):
        meta.append(f"place={ctx['current_place']}")
    if known_areas:
        meta.append("home_areas=" + ", ".join(known_areas))
    if ctx.get("profile_hints"):
        meta.append("profile=" + "; ".join(ctx["profile_hints"]))
    if ctx.get("omnesis_memories"):
        meta.append("memory=" + " | ".join(ctx["omnesis_memories"]))
    if ctx.get("earlier_day_notes"):
        meta.append("earlier_today=" + " | ".join(ctx["earlier_day_notes"]))
    recent = [
        f"U: {t['user_text']} -> A: {t['assistant_text']}"
        for t in (ctx.get("recent_turns") or [])
        if t.get("user_text") and t.get("assistant_text")
    ]
    if recent:
        meta.append("recent_turns=" + " ; ".join(recent))
    return f"[Context: {' | '.join(meta)}]\n{text}"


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


def _stt_endpoint(base_url: str) -> str:
    u = base_url.strip().rstrip("/")
    if u.endswith("/audio/transcriptions") or u.endswith("/inference"):
        return u
    return u.removesuffix("/v1") + "/v1/audio/transcriptions"


def transcribe_audio(
    audio_bytes: bytes,
    *,
    locale: str = "it-IT",
    stt_url: str | None = None,
    stt_model: str | None = None,
    stt_api_key: str | None = None,
    http_client: httpx.Client | None = None,
) -> str:
    """Transcribe WAV audio bytes through a local Whisper-compatible HTTP server."""
    raw_url = (stt_url if stt_url is not None else os.environ.get("GENIUS_STT_URL", "")).strip()
    if not raw_url:
        raise ValueError("GENIUS_STT_URL is not configured")
    endpoint = _stt_endpoint(raw_url)
    model = (stt_model if stt_model is not None else os.environ.get("GENIUS_STT_MODEL", "whisper-1")).strip() or "whisper-1"
    api_key = (stt_api_key if stt_api_key is not None else os.environ.get("GENIUS_STT_API_KEY", "")).strip() or None
    language = locale.split("-")[0].split("_")[0].strip().lower() or "it"

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0))
    try:
        resp = client.post(
            endpoint,
            headers=headers,
            files={"file": ("command.wav", audio_bytes, "audio/wav")},
            data={"model": model, "language": language, "temperature": "0.0", "response_format": "json"},
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            return str(data.get("text") or "").strip()
        return ""
    finally:
        if own_client:
            client.close()


def run_audio_turn(
    engine: GeniusEngine,
    *,
    audio_bytes: bytes,
    device_id: str = "unknown",
    device_kind: str = "mobile",
    locale: str = "it-IT",
    current_place: str | None = None,
    wifi_ssid: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    tz_offset_minutes: int = 0,
    stt_url: str | None = None,
    stt_model: str | None = None,
    stt_api_key: str | None = None,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    http_client: httpx.Client | None = None,
    tool_cache: ToolRegistryCache | None = None,
) -> dict:
    """Single-hop voice turn inside Genius: WAV -> local Whisper STT -> run_turn() -> spoken reply."""
    t_total = time.perf_counter()
    t_stt = time.perf_counter()
    text = transcribe_audio(
        audio_bytes,
        locale=locale,
        stt_url=stt_url,
        stt_model=stt_model,
        stt_api_key=stt_api_key,
        http_client=http_client,
    )
    stt_ms = int((time.perf_counter() - t_stt) * 1000)

    if not text:
        total_ms = int((time.perf_counter() - t_total) * 1000)
        return {
            "text": "",
            "speech": "",
            "place": current_place,
            "services_queried": [],
            "tools_used": [],
            "fast_path": False,
            "timing_ms": {"stt": stt_ms, "turn": 0, "total": total_ms},
        }

    t_turn = time.perf_counter()
    res = run_turn(
        engine,
        text=text,
        device_id=device_id,
        device_kind=device_kind,
        locale=locale,
        current_place=current_place,
        wifi_ssid=wifi_ssid,
        latitude=latitude,
        longitude=longitude,
        tz_offset_minutes=tz_offset_minutes,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        http_client=http_client,
        tool_cache=tool_cache,
    )
    turn_ms = int((time.perf_counter() - t_turn) * 1000)
    total_ms = int((time.perf_counter() - t_total) * 1000)
    res["text"] = text
    res["timing_ms"] = {"stt": stt_ms, "turn": turn_ms, "total": total_ms}
    return res


def _record_turn_events(
    engine: GeniusEngine,
    *,
    text: str,
    speech: str,
    device_id: str,
    device_kind: str,
    now_ms: int,
    resolved_place: str | None,
    wifi_ssid: str | None,
    latitude: float | None,
    longitude: float | None,
    tz_offset_minutes: int,
) -> None:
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
    tool_cache: ToolRegistryCache | None = None,
) -> dict:
    """Execute one complete voice/text turn through Genius (context -> MCP cache/routing -> fast-path/LLM -> memory)."""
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
    active_sessions: dict[str, McpHttpSession] = {}
    # exposed_tool_name -> (service_id, url, token, remote_tool_name)
    bindings: dict[str, tuple[str, str, str | None, str]] = {}
    openai_tools: list[dict] = []
    services_queried: list[str] = []
    tools_used: list[str] = []
    known_areas: list[str] = []

    def _get_or_open_session(svc_id: str, url: str, token: str | None) -> McpHttpSession | None:
        existing = active_sessions.get(svc_id)
        if existing is not None:
            return existing
        sess = McpHttpSession(client, url, token=token)
        if not sess.initialize():
            return None
        active_sessions[svc_id] = sess
        return sess

    try:
        # 1. Domain-narrow services and load tools from cache (lazy MCP connect on actual call!)
        candidate_services = _filter_services_for_query(ctx["active_services"], text)
        token_by_id = {
            s["id"]: s.get("token") for s in engine.db.list_services(enabled_only=True, include_token=True)
        }

        for idx, svc in enumerate(candidate_services, start=1):
            svc_id = svc["id"]
            svc_url = svc["url"]
            svc_token = token_by_id.get(svc_id)
            cached = tool_cache.get(svc_id, svc_url, svc_token) if tool_cache is not None else None
            if cached is not None:
                raw_tools = cached.tools
                svc_areas = cached.areas
            else:
                sess = _get_or_open_session(svc_id, svc_url, svc_token)
                if sess is None:
                    continue
                raw_tools = sess.list_tools()
                svc_areas = []
                if any(t.get("name") == "homeassistant__GetLiveContext" for t in raw_tools):
                    live_lights = sess.call_tool("homeassistant__GetLiveContext", {"domain": "light"})
                    svc_areas = _extract_areas_from_live_context(live_lights)
                if tool_cache is not None and raw_tools:
                    tool_cache.put(svc_id, svc_url, svc_token, raw_tools, svc_areas)

            services_queried.append(svc_id)
            if svc_areas:
                known_areas.extend(svc_areas)

            pruned_tools = _select_tools_for_query(raw_tools, text)
            for tool in pruned_tools:
                tname = tool.get("name")
                if not tname:
                    continue
                exposed = _unique_tool_name(tname, idx, set(bindings.keys()))
                bindings[exposed] = (svc_id, svc_url, svc_token, tname)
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

        known_areas = sorted(set(known_areas), key=str.lower)

        # 2. Level-4 zero-LLM fast-path for unambiguous single-room light commands (<300ms)
        remote_to_binding = {b[3]: b for b in bindings.values()}
        fast_cmd = _try_parse_fast_light_command(text, known_areas, set(remote_to_binding.keys()))
        if fast_cmd is not None:
            remote_name, cmd_args, spoken_reply = fast_cmd
            svc_id, svc_url, svc_token, _ = remote_to_binding[remote_name]
            sess = _get_or_open_session(svc_id, svc_url, svc_token)
            if sess is not None:
                result_text = sess.call_tool(remote_name, cmd_args)
                if _is_ha_action_success(result_text):
                    tools_used.append(remote_name)
                    _record_turn_events(
                        engine,
                        text=text,
                        speech=spoken_reply,
                        device_id=device_id,
                        device_kind=device_kind,
                        now_ms=now_ms,
                        resolved_place=resolved_place,
                        wifi_ssid=wifi_ssid,
                        latitude=latitude,
                        longitude=longitude,
                        tz_offset_minutes=tz_offset_minutes,
                    )
                    return {
                        "speech": spoken_reply,
                        "place": resolved_place,
                        "services_queried": services_queried,
                        "tools_used": tools_used,
                        "fast_path": True,
                    }

        # 3. Build single-turn messages with static system prompt (KV-cache friendly,
        # and avoids tool-less assistant history causing in-context tool-call skipping)
        messages: list[dict] = [
            {"role": "system", "content": _build_static_system_prompt(locale)},
            {"role": "user", "content": _build_user_message(text, ctx, local_dt, known_areas or None)},
        ]

        # 4. Tool-calling loop against local LLM
        llm_headers = {"Content-Type": "application/json"}
        if api_key:
            llm_headers["Authorization"] = f"Bearer {api_key}"

        speech = ""
        for _ in range(MAX_STEPS):
            req_body: dict = {
                "model": model,
                "messages": messages,
                "max_tokens": 384,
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
                    svc_id, svc_url, svc_token, remote_name = binding
                    sess = _get_or_open_session(svc_id, svc_url, svc_token)
                    if sess is None:
                        result_text = f"Error: could not connect to service '{svc_id}'"
                    else:
                        tools_used.append(remote_name)
                        result_text = sess.call_tool(remote_name, parsed_args)
                        vr = _extract_fast_reply(remote_name, parsed_args, result_text, locale)
                        if vr:
                            fast_voice_replies.append(vr)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or uuid.uuid4().hex[:8],
                        "content": result_text,
                    }
                )

            # Fast-path: if every tool call produced a ready-to-speak reply, skip the 2nd LLM roundtrip
            if fast_voice_replies and len(fast_voice_replies) == len(tool_calls):
                speech = " ".join(fast_voice_replies)
                break

        # 5. Record turn (+ optional passive place visit) into Genius memory
        _record_turn_events(
            engine,
            text=text,
            speech=speech,
            device_id=device_id,
            device_kind=device_kind,
            now_ms=now_ms,
            resolved_place=resolved_place,
            wifi_ssid=wifi_ssid,
            latitude=latitude,
            longitude=longitude,
            tz_offset_minutes=tz_offset_minutes,
        )

        return {
            "speech": speech,
            "place": resolved_place,
            "services_queried": services_queried,
            "tools_used": tools_used,
            "fast_path": False,
        }
    finally:
        for sess in active_sessions.values():
            sess.close()
        if own_client:
            client.close()
