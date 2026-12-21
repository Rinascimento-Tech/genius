# Genius

Local-first adaptive context engine for a **Personal OS**.

Genius sits between your **edge devices** (wearables like Manent, phones, desktops, robotics), your **long-term memory archive** (optional Omnesis bridge), and your **domain MCP servers** (shopping, home automation, industrial workflows).

## Architecture

- **Edge devices (Manent / mobile / desktop):** senses & voice, fast local read-through cache (< 2s latency even offline), passive Wi-Fi/GPS observations.
- **Genius (this service):** single source of truth for semantic places, living user profile (30-day decay), anti-annoyance dismissal brake, quiet hours, privacy controls (Incognito pause, right to forget, full JSON export), and just-in-time MCP service routing.
- **Omnesis (optional):** long-term archival memory and semantic search (`OMNESIS_URL` + `OMNESIS_TOKEN`). Genius works 100% standalone when Omnesis is not configured.
- **Domain MCPs:** vertical tools (e.g. `spesa-mcp`, Home Assistant, ERP/factory MCPs).

## Quick start

```bash
uv sync
uv run pytest
uv run genius serve --port 8770
```

## Endpoints

- `GET /health`
- `POST /genius/events` — idempotent batched ingestion (`place_visit`, `voice_turn`, `dismissal`, `feedback`)
- `GET /genius/context` — compact context snapshot + active MCP services + optional Omnesis recall
- `POST /genius/distill` — passive place clustering + daily summary distillation
- `GET|POST /genius/places` — manage semantic places
- `GET|POST /genius/services` — manage external MCP/service registry
- `POST /genius/privacy/pause` — Incognito mode (pause learning for N minutes)
- `DELETE /genius/privacy/forget` — erase a day's events and summary
- `GET /genius/export` — full portable JSON export
- `POST /mcp` — Streamable HTTP MCP interface (`get_context`, `record_event`, `list_places`, `list_services`, `distill_day`, `pause_learning`, `forget_today`)
