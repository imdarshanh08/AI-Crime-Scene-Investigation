"""Saved Evidence Graph workspaces (GRF-WS): named views of one investigation's graph.

A workspace stores how the graph was being looked at (scope, filters, time window, layout, focus
item, expand depth) and the investigator's note. It never stores or changes evidence or
relationships, and loading one changes only the view.

Files: <outputs>/graph_workspaces/<case>/<workspace_id>.json, written atomically. Saving under an
existing name adds a new version; nothing is overwritten or deleted. Every file records its
investigation, and a file is used only by that investigation.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

DIRNAME = "graph_workspaces"
NAME_MAX = 60
NOTE_MAX = 2000

# Page widget keys a workspace restores, with the kind of value each holds.
VIEW_KEYS: Dict[str, str] = {
    "g_types": "list", "g_rels": "list", "g_cams": "list", "g_review_status": "list",
    "g_minconf": "float", "g_time_mode": "str", "g_layout": "str", "g_colour": "str",
    "g_rel_window": "float_pair", "g_abs_window": "datetime_pair",
    "g_depth": "int", "g_thumbs": "bool", "g_edge_labels": "bool",
}


def _root(output_dir: Optional[Path] = None) -> Path:
    from core import config

    return Path(output_dir or config.OUTPUT_DIR) / DIRNAME


def _case_dir(case_id: str, output_dir: Optional[Path] = None) -> Path:
    return _root(output_dir) / re.sub(r"[^A-Za-z0-9._-]", "_", case_id)


def _require_case(case_id: str) -> str:
    from storage import db_manager

    case_id = str(case_id or "").strip()
    if not case_id or db_manager.get_investigation(case_id) is None:
        raise ValueError("A workspace belongs to an existing investigation; none is selected.")
    return case_id


def _encode(kind: str, value: Any) -> Any:
    if value is None:
        return None
    if kind == "datetime_pair":
        return [v.isoformat() if isinstance(v, (datetime, date)) else str(v) for v in value]
    if kind in ("list", "float_pair"):
        return list(value)
    return value


def _decode(kind: str, value: Any) -> Any:
    if value is None:
        return None
    if kind == "list":
        return [str(v) for v in value]
    if kind == "float_pair":
        return tuple(float(v) for v in value)
    if kind == "datetime_pair":
        return tuple(datetime.fromisoformat(str(v)) for v in value)
    if kind == "float":
        return float(value)
    if kind == "int":
        return int(value)
    if kind == "bool":
        return bool(value)
    return str(value)


def capture_view(state: Dict[str, Any]) -> Dict[str, Any]:
    """The restorable view settings currently held in a session state mapping."""
    return {k: _encode(kind, state[k]) for k, kind in VIEW_KEYS.items() if k in state}


def save_workspace(case_id: str, name: str, view: Dict[str, Any], note: str = "",
                   scope_source_id: Optional[str] = None, focus_node: Optional[str] = None,
                   output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Save a new workspace version; returns the stored record."""
    case_id = _require_case(case_id)
    name = " ".join(str(name or "").split())
    if not name:
        raise ValueError("Give the workspace a name.")
    if len(name) > NAME_MAX:
        raise ValueError(f"Workspace names are at most {NAME_MAX} characters.")
    if scope_source_id:
        from storage import db_manager

        src = db_manager.get_source_by_id(scope_source_id)
        if not src or str(src.get("investigation_id") or "") != case_id:
            raise ValueError("The chosen recording does not belong to this investigation.")
    previous = [w for w in list_workspace_versions(case_id, output_dir) if w["name"].lower() == name.lower()]
    record = {
        "workspace_id": f"GWS-{datetime.now().strftime('%Y%m%d%H%M%S%f')}-{uuid.uuid4().hex[:6].upper()}",
        "investigation_id": case_id,
        "name": name,
        "version": len(previous) + 1,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "note": str(note or "")[:NOTE_MAX],
        "scope_source_id": scope_source_id or None,
        "focus_node": focus_node or None,
        "view": {k: v for k, v in view.items() if k in VIEW_KEYS},
    }
    folder = _case_dir(case_id, output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{record['workspace_id']}.json"
    if target.exists():  # practically impossible (timestamp + random part); never overwrite
        raise FileExistsError(target.name)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return record


def list_workspace_versions(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Every saved version for this investigation, newest first. Files of other cases are skipped."""
    folder = _case_dir(str(case_id or ""), output_dir) if case_id else None
    if folder is None or not folder.is_dir():
        return []
    out = []
    for path in folder.glob("GWS-*.json"):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rec.get("investigation_id") == case_id and isinstance(rec.get("view"), dict):
            out.append(rec)
    return sorted(out, key=lambda r: (r.get("saved_at", ""), r.get("workspace_id", "")), reverse=True)


def list_workspaces(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The latest version of each named workspace, newest first, with its version count."""
    latest: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    for rec in list_workspace_versions(case_id, output_dir):
        key = rec["name"].lower()
        counts[key] = counts.get(key, 0) + 1
        latest.setdefault(key, rec)
    return [{**rec, "versions": counts[rec["name"].lower()]} for rec in latest.values()]


def load_workspace(case_id: str, workspace_id: str, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    case_id = _require_case(case_id)
    for rec in list_workspace_versions(case_id, output_dir):
        if rec["workspace_id"] == workspace_id:
            return rec
    raise ValueError("That workspace does not belong to the selected investigation.")


def restore_view(record: Dict[str, Any], available: Dict[str, Iterable[Any]]) -> Tuple[Dict[str, Any], List[str]]:
    """Session-state values for a saved view, keeping only what the current graph still offers.

    ``available`` maps a list key (``g_types``...) or ``g_layout``/``g_time_mode``/``g_colour`` to
    the options the page offers now. Returns (values, notes about anything left out).
    """
    values: Dict[str, Any] = {}
    dropped: List[str] = []
    for key, raw in (record.get("view") or {}).items():
        kind = VIEW_KEYS.get(key)
        if kind is None:
            continue
        try:
            value = _decode(kind, raw)
        except (TypeError, ValueError):
            dropped.append(f"{key}: unreadable value")
            continue
        if key in available and value is not None:
            allowed = set(available[key])
            if kind == "list":
                kept = [v for v in value if v in allowed]
                gone = [v for v in value if v not in allowed]
                if gone:
                    dropped.append(f"{key}: {', '.join(gone)} no longer in this graph")
                value = kept
            elif value not in allowed:
                dropped.append(f"{key}: '{value}' is not available")
                continue
        values[key] = value
    return values, dropped
