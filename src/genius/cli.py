"""CLI for Genius Personal OS (serve, mcp-stdio, distill, export)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import create_mcp_server, run_http
from .db import DEFAULT_DB_PATH, GeniusDB
from .engine import GeniusEngine


def main() -> None:
    parser = argparse.ArgumentParser(prog="genius", description="Genius local-first Personal OS context engine.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite database path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run HTTP API + Streamable HTTP MCP (/mcp)")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    sub.add_parser("mcp-stdio", help="Run Genius as a stdio MCP server")

    p_dist = sub.add_parser("distill", help="Run place discovery and daily distillation")
    p_dist.add_argument("--day", default=None)
    p_dist.add_argument("--osm", action="store_true", help="Enable OSM Nominatim lookup for unnamed places")

    sub.add_parser("export", help="Export full Genius state as JSON")

    args = parser.parse_args()

    if args.cmd == "serve":
        run_http(host=args.host, port=args.port, db_path=args.db)
    elif args.cmd == "mcp-stdio":
        engine = GeniusEngine(GeniusDB(args.db))
        create_mcp_server(engine).run(transport="stdio")
    elif args.cmd == "distill":
        engine = GeniusEngine(GeniusDB(args.db))
        print(json.dumps(engine.distill(day=args.day, enable_osm=args.osm), indent=2, ensure_ascii=False))
    elif args.cmd == "export":
        engine = GeniusEngine(GeniusDB(args.db))
        print(json.dumps(engine.export_all(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
