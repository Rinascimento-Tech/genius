"""Optional, pluggable Omnesis long-term memory bridge (zero hard dependency)."""

from __future__ import annotations

import json
import os
import urllib.request


class OmnesisBridge:
    """Optional bridge to an Omnesis personal memory gateway.

    Configured via `OMNESIS_URL` and optional `OMNESIS_TOKEN`. When unconfigured or unreachable,
    every method degrades safely to a no-op so Genius works 100% standalone.
    """

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> None:
        self.base_url = (base_url if base_url is not None else os.environ.get("OMNESIS_URL", "")).strip().rstrip("/")
        self.token = (token if token is not None else os.environ.get("OMNESIS_TOKEN", "")).strip() or None
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def recall_memories(self, query: str, *, limit: int = 3) -> list[str]:
        """Query Omnesis for concise historical context relevant to `query`."""
        if not self.enabled or not query.strip():
            return []
        payload = json.dumps({"query": query.strip(), "limit": limit}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/search",
            data=payload,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    return []
                body = json.loads(resp.read().decode("utf-8"))
            if not isinstance(body, dict):
                return []
            results = body.get("results") or body.get("items") or []
            if not isinstance(results, list):
                return []
            snippets: list[str] = []
            for item in results[:limit]:
                if not isinstance(item, dict):
                    continue
                raw = item.get("snippet") or item.get("summary") or item.get("title")
                if isinstance(raw, str) and raw.strip():
                    snippets.append(raw.strip()[:200])
            return snippets
        except Exception:
            return []

    def push_daily_summary(self, day: str, summary: str) -> bool:
        """Archive a distilled daily summary into Omnesis as a note/document."""
        if not self.enabled or not summary.strip():
            return False
        payload = json.dumps(
            {
                "title": f"Genius daily summary — {day}",
                "text": summary,
                "source": "genius-os",
                "day": day,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/notes",
            data=payload,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False
