"""Central Evidence Library view of one investigation (read-only).

Evidence reaches a case by three routes: an INVESTIGATE upload, an import of a FIND search
(`IMPORTED_FROM_FIND` custody event) or an import of a PROTECT alert (`IMPORTED_FROM_PROTECT`).
This module lists every registered file of the case once, with its route, the reference that
links it back to its origin (FIND search, PROTECT alert), its SHA-256 at intake, its Gatekeeper
lifecycle state and how many custody events it has. It reads only; nothing is created, moved or
re-registered.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

ROUTES = {
    "IMPORTED_FROM_FIND": "FIND import",
    "IMPORTED_FROM_PROTECT": "PROTECT import",
}
DEFAULT_ROUTE = "INVESTIGATE upload"
_REF = re.compile(r"\b(SRCH-[A-Z]+-[0-9A-Z-]+|ALT-[A-Za-z0-9-]+|INC-[A-Za-z0-9-]+)")


def _custody(case_id: str) -> Dict[str, List[Dict[str, Any]]]:
    from storage import db_manager

    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT source_id, action, details, timestamp FROM chain_of_custody_events "
                            "WHERE case_id = ? ORDER BY rowid", (case_id,)).fetchall()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(str(r["source_id"] or ""), []).append(dict(r))
    return out


def route_of(source: Dict[str, Any], events: List[Dict[str, Any]]) -> Dict[str, str]:
    """How the file entered the case, and the reference back to its origin (empty when not recorded)."""
    imports = [(i, ev) for i, ev in enumerate(events) if ROUTES.get(str(ev.get("action") or ""))]
    refs = ", ".join(dict.fromkeys(r for _, ev in imports for r in _REF.findall(str(ev.get("details") or ""))))
    if imports and imports[0][0] == 0:            # the first custody record of the file is the import itself
        first = imports[0][1]
        return {"route": ROUTES[first["action"]], "reference": refs, "routed_at": str(first.get("timestamp") or "")}
    if not imports and str(source.get("source_id") or "").startswith("src_prot_"):   # imports before custody events
        return {"route": "PROTECT import", "reference": "", "routed_at": ""}
    later = sorted({ROUTES[ev["action"]] for _, ev in imports})
    note = f"later {', '.join(later)}: {refs}" if later else ""
    # An INTAKE event names the exact route (for example "Settings sample loader"); older files have none.
    intake = next((ev for ev in events if ev.get("action") == "INTAKE"), None)
    m = re.search(r"route=([^;]+)", str((intake or {}).get("details") or ""))
    route = m.group(1).strip() if m else DEFAULT_ROUTE
    return {"route": route, "reference": note, "routed_at": str(source.get("upload_time") or "")}


def case_library(case_id: str) -> List[Dict[str, Any]]:
    """Every registered file of the case, once, with route, reference, hash, lifecycle and custody count."""
    if not case_id:
        return []                                       # never "all cases"
    from services.gatekeeper.gatekeeper import get_lifecycle_state
    from ui import case_scope

    from storage import forensic_store

    custody = _custody(case_id)
    obs = case_scope.observations(case_id)
    reviews = (obs.groupby(["Source ID", "Review Status"]).size().unstack(fill_value=0)
               if not obs.empty and "Review Status" in obs.columns else None)
    rows = []
    for s in case_scope.sources(case_id):         # same rows as the rest of the Repository (test records excluded)
        events = custody.get(str(s["source_id"]), [])
        lc = get_lifecycle_state(s["source_id"]) or {}
        ex = forensic_store.latest_for_hash(str(s.get("sha256_hash") or "")) if s.get("sha256_hash") else None
        rv = reviews.loc[s["source_id"]].to_dict() if reviews is not None and s["source_id"] in reviews.index else {}
        rows.append({
            "source_id": s["source_id"], "name": s.get("source_name", ""), "modality": s.get("modality", ""),
            "camera_id": s.get("camera_id", ""), **route_of(s, events),
            "sha256": str(s.get("sha256_hash") or ""), "lifecycle": lc.get("state", "not recorded"),
            "custody_events": len(events), "file_present": bool(s.get("file_path")) and Path(s["file_path"]).is_file(),
            "processing": s.get("processing_status") or "not processed",
            "forensic": (f"{ex.get('assessment') or ex.get('status')} ({ex.get('exam_id')})" if ex else "no completed examination"),
            "observations": int(sum(rv.values())), "pending_review": int(rv.get("Pending", 0)),
        })
    return rows


def route_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {DEFAULT_ROUTE: 0, "FIND import": 0, "PROTECT import": 0}   # other recorded routes are added as found
    for r in rows:
        counts[r["route"]] = counts.get(r["route"], 0) + 1
    return counts
