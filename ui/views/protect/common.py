"""Shared helpers for the PROTECT command centre: modes, alert labels, camera status and stored settings."""
from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from services.protect.protect_engine import (
    CONN_AUTH_FAILED,
    CONN_CONNECTED,
    CONN_CONNECTING,
    CONN_DISCONNECTED,
    CONN_STREAM_UNAVAILABLE,
    CONN_UNKNOWN,
    CONN_UNSUPPORTED,
    CONNECTION_STATUSES,
    OPERATOR_LABEL,
)

# Mode selector. The branch token "Testing" (RECORDED) is kept from the earlier page.
MODE_LABEL = "Select Surveillance Ingestion Mode"
MODE_RECORDED = "🎞️ RECORDED — Testing & simulation on recorded footage"
MODE_LIVE = "📡 LIVE — RTSP / IP camera monitoring"
MODE_OPTIONS = [MODE_RECORDED, MODE_LIVE]

TIME_BASIS = "PROTECT pass wall clock, unverified"
NOT_CONFIRMED = "An automated detection is a candidate for review, not a confirmed incident."
PRIORITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"]
NOT_TESTED = "Not tested"

STATUS_VARIANT = {
    CONN_CONNECTED: "success",
    CONN_CONNECTING: "cyan",
    CONN_DISCONNECTED: "danger",
    CONN_AUTH_FAILED: "danger",
    CONN_STREAM_UNAVAILABLE: "warning",
    CONN_UNSUPPORTED: "warning",
    CONN_UNKNOWN: "warning",
    NOT_TESTED: "neutral",
    "Simulation channel": "cyan",
}


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def is_recorded(mode: str) -> bool:
    return "Testing" in str(mode or "")


def is_sim_alert(a: Dict[str, Any]) -> bool:
    return ("[SIMULATION]" in str(a.get("title") or "") or "SIM" in str(a.get("camera_id") or "")
            or "SIM" in str(a.get("rule_id") or ""))


def camera_is_simulation(cam: Dict[str, Any]) -> bool:
    return "SIM" in str(cam.get("camera_id") or "").upper() or str(cam.get("rtsp_url") or "").startswith("sim://")


def alert_kind(a: Dict[str, Any]) -> Tuple[str, str]:
    """(category label, what produced it), from the stored rule and category, never guessed beyond them."""
    rule_id = str(a.get("rule_id") or "")
    cat = str(a.get("category") or "")
    if rule_id == "SYS-CONN":
        return "Stream health (not a security alert)", "Bounded stream pass: connection state"
    if cat == "ACOUSTIC_IMPULSE" or "ACOUSTIC" in rule_id.upper():
        return "Acoustic impulse candidate", "Measured audio impulse rule (no sound model confidence)"
    labels = {
        "ZONE_INTRUSION": "Restricted zone entry", "SCHEDULE_ENTRY": "Entry during monitoring schedule",
        "CROWD_SURGE": "Crowd count above threshold", "CAMERA_TAMPERING": "Possible camera tampering (image check)",
        "CONFRONTATION": "Possible confrontation (proximity rule)", "WEAPON_LIKE": "Weapon-like object candidate",
        "WEAPON_OBSERVATION": "Weapon-like object candidate", "ABANDONED_OBJECT": "Unattended object candidate",
    }
    return labels.get(cat, cat.replace("_", " ").title() or "Rule candidate"), f"{_detector_label()} + ByteTrack with a PROTECT rule"


def detector_score_text(a: Dict[str, Any]) -> str:
    """Rule-based alerts carry no model confidence; a stored detector class score is shown as just that."""
    rf: Dict[str, Any] = {}
    try:
        raw = a.get("risk_factors_json")
        rf = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except (TypeError, ValueError):
        rf = {}
    conf = float(a.get("ai_confidence") or 0.0)
    if conf <= 0.0 or "NO_MODEL_CONFIDENCE" in json.dumps(rf):
        return "none (rule-based alert; no model confidence)"
    pct = conf * 100 if conf <= 1.0 else conf
    return f"{pct:.0f}% detector class score for the object (not the probability that the event happened)"


def operator_name() -> str:
    name = str(st.session_state.get("protect_reviewer_name") or "").strip()
    return f"{name} (self-declared, not authenticated)" if name else OPERATOR_LABEL


def esc(v: Any) -> str:
    return escape(str(v if v is not None else ""))


# ---------------------------------------------------------------- camera status on the wall
def status_from_health(health: str) -> Tuple[str, str]:
    """Status and note from the stored ``health_status`` (a record, not a fresh test)."""
    h = str(health or "").strip()
    if h == "ONLINE":
        return CONN_CONNECTED, "stored status from an earlier test or pass; not re-tested in this session"
    if h.upper().startswith("DEMO"):
        return NOT_TESTED, "demo record; never tested"
    if h.startswith("OFFLINE (") and h.endswith(")"):
        inner = h[len("OFFLINE ("):-1]
        if inner in CONNECTION_STATUSES:
            return inner, "stored status; not re-tested in this session"
        if inner.lower() == "unreachable":
            return CONN_DISCONNECTED, "stored status; not re-tested in this session"
    if h.upper() in ("DISCONNECTED", "INTERRUPTED"):
        return CONN_DISCONNECTED, "stored status; not re-tested in this session"
    return NOT_TESTED, f"stored status '{h or 'none'}'"


def wall_status(cam: Dict[str, Any], registry_summary: Dict[str, Dict[str, Any]],
                tests: Dict[str, Dict[str, Any]], loop: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """(status, note) for one camera card. Session evidence (a test or pass just run) wins over stored status."""
    if camera_is_simulation(cam):
        return "Simulation channel", "replays recorded footage; not a live camera"
    cid = str(cam.get("camera_id"))
    if loop and loop.get("active") and loop.get("cam") == cid and not loop.get("done"):
        return CONN_CONNECTING, "bounded monitoring passes running"
    mon = registry_summary.get(cid)
    if mon is not None and not mon.get("connected", True):
        return CONN_DISCONNECTED, "the last pass in this session could not read the stream"
    t = tests.get(cid)
    if t:
        return t["status"], f"tested {t.get('tested_at', '')}"
    if mon is not None and mon.get("processed"):
        return CONN_CONNECTED, f"{mon['processed']} frame(s) sampled in this session"
    return status_from_health(cam.get("health_status", ""))


def conn_tests() -> Dict[str, Dict[str, Any]]:
    """Connection test results of this session, per camera (masked URL, status, in-memory preview)."""
    return st.session_state.setdefault("protect_conn_results", {})


def pass_log() -> List[Dict[str, Any]]:
    return st.session_state.setdefault("protect_pass_log", [])


def log_pass(mode: str, camera_id: str, source_label: str, res: Dict[str, Any]) -> None:
    pass_log().insert(0, {
        "Ran at (wall clock)": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Mode": mode, "Camera": camera_id,
        "Source": source_label, "Status": res.get("status", "OK" if res.get("success", True) else "FAILED"),
        "Frames sampled": res.get("frames_sampled", res.get("frames_analyzed", 0)),
        "Alerts raised": res.get("alerts_generated", 0), "Alerts suppressed (cap)": res.get("alerts_suppressed", 0),
    })
    del pass_log()[20:]


def latest_snapshot(camera_id: str, alerts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for a in alerts:
        if a.get("camera_id") == camera_id and a.get("snapshot_path") and Path(str(a["snapshot_path"])).is_file():
            return a
    return None


# ---------------------------------------------------------------- settings without a schema change
DEFAULT_PREFS = {"chime_enabled": True, "banner_min_priority": "HIGH", "important_min_priority": "MEDIUM",
                 "important_include_simulation": True}


def settings_path() -> Path:
    from core import config

    return Path(config.PROTECT_DIR) / "command_centre_settings.json"


def load_settings() -> Dict[str, Any]:
    """Camera groups and alert preferences, kept in a small JSON file (no database schema change)."""
    data: Dict[str, Any] = {}
    p = settings_path()
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            data = {}
    groups = {str(k): [str(c) for c in v] for k, v in (data.get("camera_groups") or {}).items() if isinstance(v, list)}
    prefs = dict(DEFAULT_PREFS)
    prefs.update({k: v for k, v in (data.get("alert_preferences") or {}).items() if k in DEFAULT_PREFS})
    return {"camera_groups": groups, "alert_preferences": prefs, "updated_at": data.get("updated_at", "")}


def save_settings(settings: Dict[str, Any]) -> None:
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {"camera_groups": settings.get("camera_groups", {}), "alert_preferences": settings.get("alert_preferences", {}),
           "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(p)


def at_least(priority: str, minimum: str) -> bool:
    p = str(priority or "").upper()
    return p in PRIORITIES and PRIORITIES.index(p) <= PRIORITIES.index(minimum if minimum in PRIORITIES else "HIGH")
