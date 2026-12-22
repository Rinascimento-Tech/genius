"""HTTP API + Streamable HTTP MCP server for Genius Personal OS."""

from __future__ import annotations

import functools
import os
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from .db import DEFAULT_DB_PATH, GeniusDB
from .engine import GeniusEngine
from .omnesis import OmnesisBridge
from .turn import ToolRegistryCache, run_audio_turn, run_turn

MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MiB (~2.5 minutes of 16 kHz mono PCM)


def _parse_tz_offset(raw: object) -> int:
    if raw is None or raw == "":
        return 0
    val = int(raw)  # type: ignore[arg-type]
    if val < -840 or val > 840:
        raise ValueError("tz_offset_minutes must be between -840 and 840")
    return val


def _parse_opt_float(raw: object, field: str) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)  # type: ignore[arg-type]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid numeric value for {field}") from exc


def _parse_str_list(raw: object, field: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(f"{field} must be a list of strings")
    return raw


def create_mcp_server(engine: GeniusEngine) -> MCPServer:
    mcp = MCPServer(
        "genius-os",
        instructions=(
            "Personal OS context engine: manages living user profile, semantic places, "
            "external capability registry, privacy controls, and optional Omnesis memory sync."
        ),
    )

    @mcp.tool()
    def get_context(current_place: str | None = None, query: str = "") -> dict:
        """Return compact Personal OS context: current place, profile hints, recent turns, and active MCP services."""
        return engine.get_context(current_place=current_place, query=query)

    @mcp.tool()
    def record_event(
        kind: str,
        payload: dict,
        device_id: str = "mcp",
        place: str | None = None,
        event_id: str | None = None,
    ) -> dict:
        """Record a passive event (place_visit, voice_turn, dismissal, feedback) idempotently."""
        return engine.ingest_events(
            [{"event_id": event_id, "kind": kind, "device_id": device_id, "place": place, "payload": payload}]
        )

    @mcp.tool()
    def list_places() -> list[dict]:
        """List all known and auto-discovered semantic places."""
        return engine.db.list_places()

    @mcp.tool()
    def list_services() -> list[dict]:
        """List registered external MCP servers and services."""
        return engine.db.list_services()

    @mcp.tool()
    def distill_day(day: str | None = None, enable_osm: bool = False) -> dict:
        """Run place clustering and daily memory distillation (optionally syncing to Omnesis)."""
        return engine.distill(day=day, enable_osm=enable_osm)

    @mcp.tool()
    def pause_learning(minutes: int = 120) -> dict:
        """Pause Genius learning (Incognito mode) for the given number of minutes (0 resumes)."""
        return engine.pause_learning(minutes)

    @mcp.tool()
    def forget_today(day: str | None = None) -> dict:
        """Erase all stored Genius events and summary for today (or YYYY-MM-DD)."""
        return engine.forget_day(day)

    return mcp


def create_app(db_path: Path | str | None = None, omnesis: OmnesisBridge | None = None) -> Starlette:
    db = GeniusDB(db_path or DEFAULT_DB_PATH)
    engine = GeniusEngine(db, omnesis=omnesis)
    tool_cache = ToolRegistryCache()
    http_holder: dict[str, httpx.Client | None] = {"client": None}
    mcp = create_mcp_server(engine)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "genius-os", "omnesis_connected": engine.omnesis.enabled})

    async def post_events(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            events = body.get("events") if isinstance(body, dict) else body
            if not isinstance(events, list):
                return JSONResponse({"error": "expected list of events"}, status_code=400)
            tz_offset = _parse_tz_offset(body.get("tz_offset_minutes", 0) if isinstance(body, dict) else 0)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        res = await anyio.to_thread.run_sync(
            functools.partial(engine.ingest_events, events, tz_offset_minutes=tz_offset)
        )
        return JSONResponse(res)

    async def get_context_ep(request: Request) -> JSONResponse:
        qp = request.query_params
        try:
            lat = _parse_opt_float(qp.get("lat"), "lat")
            lon = _parse_opt_float(qp.get("lon"), "lon")
            tz_offset = _parse_tz_offset(qp.get("tz_offset_minutes"))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        res = await anyio.to_thread.run_sync(
            functools.partial(
                engine.get_context,
                current_place=qp.get("place") or None,
                wifi_ssid=qp.get("wifi_ssid") or None,
                latitude=lat,
                longitude=lon,
                query=qp.get("query", ""),
                tz_offset_minutes=tz_offset,
            )
        )
        return JSONResponse(res)

    async def post_distill(request: Request) -> JSONResponse:
        raw = await request.body()
        try:
            body = await request.json() if raw else {}
            if not isinstance(body, dict):
                return JSONResponse({"error": "expected JSON object"}, status_code=400)
            tz_offset = _parse_tz_offset(body.get("tz_offset_minutes", 0))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        res = await anyio.to_thread.run_sync(
            functools.partial(
                engine.distill,
                day=body.get("day"),
                tz_offset_minutes=tz_offset,
                enable_osm=bool(body.get("enable_osm", False)),
                push_to_omnesis=bool(body.get("push_to_omnesis", True)),
            )
        )
        return JSONResponse(res)

    async def places_ep(request: Request) -> JSONResponse:
        if request.method == "GET":
            return JSONResponse({"places": engine.db.list_places()})
        try:
            body = await request.json()
            if not isinstance(body, dict) or not body.get("id") or not body.get("name"):
                return JSONResponse({"error": "id and name are required"}, status_code=400)
            lat = _parse_opt_float(body.get("latitude"), "latitude")
            lon = _parse_opt_float(body.get("longitude"), "longitude")
            radius = _parse_opt_float(body.get("radius_meters", 150.0), "radius_meters") or 150.0
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        saved = engine.db.upsert_place(
            place_id=str(body["id"]),
            name=str(body["name"]),
            wifi_ssid=str(body["wifi_ssid"]) if body.get("wifi_ssid") else None,
            latitude=lat,
            longitude=lon,
            radius_meters=radius,
            source=str(body.get("source", "user")),
        )
        return JSONResponse(saved)

    async def services_ep(request: Request) -> JSONResponse:
        if request.method == "GET":
            return JSONResponse({"services": engine.db.list_services()})
        try:
            body = await request.json()
            if not isinstance(body, dict) or not body.get("id") or not body.get("name") or not body.get("url"):
                return JSONResponse({"error": "id, name, and url are required"}, status_code=400)
            domains = _parse_str_list(body.get("domains"), "domains")
            places = _parse_str_list(body.get("places"), "places")
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        saved = engine.db.upsert_service(
            service_id=str(body["id"]),
            name=str(body["name"]),
            url=str(body["url"]),
            token=str(body["token"]) if body.get("token") else None,
            domains=domains,
            places=places,
            enabled=bool(body.get("enabled", True)),
        )
        tool_cache.invalidate(str(body["id"]))
        return JSONResponse(saved)

    async def privacy_pause(request: Request) -> JSONResponse:
        raw = await request.body()
        try:
            body = await request.json() if raw else {}
            if not isinstance(body, dict):
                return JSONResponse({"error": "expected JSON object"}, status_code=400)
            minutes = int(body.get("minutes", 120))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(engine.pause_learning(minutes))

    async def privacy_forget(request: Request) -> JSONResponse:
        qp = request.query_params
        try:
            tz_offset = _parse_tz_offset(qp.get("tz_offset_minutes"))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        day = qp.get("day") or None
        return JSONResponse(engine.forget_day(day, tz_offset_minutes=tz_offset))

    async def post_turn(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            if not isinstance(body, dict) or not str(body.get("text") or "").strip():
                return JSONResponse({"error": "text is required"}, status_code=400)
            lat = _parse_opt_float(body.get("latitude"), "latitude")
            lon = _parse_opt_float(body.get("longitude"), "longitude")
            tz_offset = _parse_tz_offset(body.get("tz_offset_minutes", 0))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        try:
            res = await anyio.to_thread.run_sync(
                functools.partial(
                    run_turn,
                    engine,
                    text=str(body["text"]).strip(),
                    device_id=str(body.get("device_id") or "unknown"),
                    device_kind=str(body.get("device_kind") or "mobile"),
                    locale=str(body.get("locale") or "it-IT"),
                    current_place=str(body["place"]) if body.get("place") else None,
                    wifi_ssid=str(body["wifi_ssid"]) if body.get("wifi_ssid") else None,
                    latitude=lat,
                    longitude=lon,
                    tz_offset_minutes=tz_offset,
                    http_client=http_holder["client"],
                    tool_cache=tool_cache,
                )
            )
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"turn failed: {type(exc).__name__}"}, status_code=502)

    async def post_audio_turn(request: Request) -> JSONResponse:
        audio_bytes = await request.body()
        if not audio_bytes:
            return JSONResponse({"error": "empty audio body"}, status_code=400)
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            return JSONResponse({"error": "audio payload too large"}, status_code=413)
        h = request.headers
        try:
            lat = _parse_opt_float(h.get("x-genius-latitude"), "x-genius-latitude")
            lon = _parse_opt_float(h.get("x-genius-longitude"), "x-genius-longitude")
            tz_offset = _parse_tz_offset(h.get("x-genius-tz-offset"))
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        try:
            res = await anyio.to_thread.run_sync(
                functools.partial(
                    run_audio_turn,
                    engine,
                    audio_bytes=audio_bytes,
                    device_id=h.get("x-genius-device-id") or "unknown",
                    device_kind=h.get("x-genius-device-kind") or "mobile",
                    locale=h.get("x-genius-locale") or "it-IT",
                    current_place=h.get("x-genius-place") or None,
                    wifi_ssid=h.get("x-genius-wifi-ssid") or None,
                    latitude=lat,
                    longitude=lon,
                    tz_offset_minutes=tz_offset,
                    http_client=http_holder["client"],
                    tool_cache=tool_cache,
                )
            )
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"audio turn failed: {type(exc).__name__}"}, status_code=502)

    async def export_ep(_: Request) -> JSONResponse:
        return JSONResponse(engine.export_all())

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        client = httpx.Client(
            timeout=httpx.Timeout(45.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        http_holder["client"] = client
        try:
            async with mcp_app.router.lifespan_context(mcp_app):
                yield
        finally:
            http_holder["client"] = None
            client.close()

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/genius/events", post_events, methods=["POST"]),
        Route("/genius/context", get_context_ep, methods=["GET"]),
        Route("/genius/turn", post_turn, methods=["POST"]),
        Route("/genius/audio-turn", post_audio_turn, methods=["POST"]),
        Route("/genius/distill", post_distill, methods=["POST"]),
        Route("/genius/places", places_ep, methods=["GET", "POST"]),
        Route("/genius/services", services_ep, methods=["GET", "POST"]),
        Route("/genius/privacy/pause", privacy_pause, methods=["POST"]),
        Route("/genius/privacy/forget", privacy_forget, methods=["DELETE"]),
        Route("/genius/export", export_ep, methods=["GET"]),
        Mount("/", app=mcp_app),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


def run_http(host: str | None = None, port: int | None = None, db_path: Path | str | None = None) -> None:
    import uvicorn

    app = create_app(db_path=db_path)
    uvicorn.run(
        app,
        host=host or os.environ.get("GENIUS_HOST", "127.0.0.1"),
        port=port or int(os.environ.get("GENIUS_PORT", "8770")),
    )
