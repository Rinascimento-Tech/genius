"""Just-in-time capability & MCP service router."""

from __future__ import annotations

from .profile import detect_domains


def service_matches_place(service: dict, current_place: str | None) -> bool:
    places = service.get("places") or []
    if not places or not current_place:
        return True
    target = current_place.strip().lower()
    return any(p.strip().lower() == target for p in places)


def infer_service_domains(service: dict) -> set[str]:
    explicit = {d.strip().lower() for d in (service.get("domains") or []) if d.strip()}
    if explicit:
        return explicit
    descriptor = f"{service.get('id', '')} {service.get('name', '')}".lower()
    domains: set[str] = set()
    if any(k in descriptor for k in ("spesa", "shop", "grocery", "coop", "lidl")):
        domains.add("shopping")
    if any(k in descriptor for k in ("home", "assistant", "ha-", "domotic")):
        domains.add("home")
    if any(k in descriptor for k in ("dinner", "food", "ristor", "dining")):
        domains.add("dining")
    if any(k in descriptor for k in ("work", "erp", "factory", "fabbrica")):
        domains.add("work")
    return domains


def select_services(
    services: list[dict],
    *,
    current_place: str | None = None,
    query: str = "",
) -> list[dict]:
    """Select active MCP/external services for this turn.

    - Includes every enabled service matching `current_place` (or unrestricted).
    - Immediately wakes up a place-restricted service if `query` explicitly mentions its domain.
    """
    spoken_domains = detect_domains(query, place=None) if query else set()
    selected: list[dict] = []
    for svc in services:
        if not svc.get("enabled", True):
            continue
        if service_matches_place(svc, current_place):
            selected.append(svc)
            continue
        if spoken_domains and (spoken_domains & infer_service_domains(svc)):
            selected.append(svc)
    return selected
