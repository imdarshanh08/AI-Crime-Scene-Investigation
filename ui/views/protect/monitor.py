"""PROTECT MONITOR: camera wall, important alerts, recent passes, RECORDED replay and LIVE cameras.

RECORDED replays existing footage (the active case's CCTV evidence from the Unified Evidence Library, or PROTECT
simulation footage) in the simulation sandbox. LIVE samples RTSP/IP cameras in bounded passes; nothing runs in
the background, and a frame received while testing a camera stays in memory only (never stored as evidence).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import pandas as pd
import streamlit as st

from services.protect.protect_engine import (
    CONN_CONNECTED,
    CONN_CONNECTING,
    extract_simulation_frame,
    health_from_connection,
    mask_rtsp_credentials,
    probe_camera_connection,
    process_protect_stream_sample,
    run_progressive_simulation,
    save_uploaded_sim_video,
    unmask_with_stored,
)
from services.protect.threat_engine import get_temporal_tracker
from storage.db_manager import get_protect_alerts, get_protect_cameras, get_protect_sim_footage, save_protect_camera
from ui.theme import render_html, status_badge
from ui.views.protect import common as C

SIM_CAMERA = "CAM-SIM-01"
CASE_REPLAY_CAMERA = "CAM-SIM-CASE"
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
SCHEMES = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443, "rtmp": 1935}
_CAM_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,39}$")


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def _run_pass(**kwargs) -> Dict[str, Any]:
    """A bounded pass; an unexpected failure (model, device, codec) is reported, not raised into the page."""
    try:
        return process_protect_stream_sample(**kwargs)
    except Exception as exc:
        return {"status": "PASS_FAILED", "error": mask_rtsp_credentials(f"{type(exc).__name__}: {exc}"),
                "frames_sampled": 0, "alerts_generated": 0, "alerts_suppressed": 0}


# ================================================================ entry point
def render_monitor(mode: str, cameras: List[Dict[str, Any]], registry_summary: Dict[str, Dict[str, Any]],
                   settings: Dict[str, Any]) -> None:
    alerts = get_protect_alerts(exclude_test=True)
    _camera_wall(cameras, registry_summary, settings, alerts)

    with st.expander("Live Bounded Queue & Forensic Stream Health Telemetry", expanded=False):
        if registry_summary:
            st.dataframe(pd.DataFrame.from_dict(registry_summary, orient="index"), width="stretch")
        else:
            st.caption("No stream frames sampled yet in this app process. Run a replay or a live pass to populate "
                       "the bounded-queue telemetry.")

    left, right = st.columns([3, 2])
    with left:
        _important_alerts(alerts, settings["alert_preferences"])
    with right:
        _recent_activity(alerts)
        _quick_links()

    st.divider()
    if C.is_recorded(mode):
        _recorded_panel()
    else:
        _live_panel(cameras)


# ================================================================ camera wall
def _camera_wall(cameras, registry_summary, settings, alerts) -> None:
    st.subheader("Camera wall")
    groups = settings.get("camera_groups") or {}
    g1, g2 = st.columns([2, 1])
    group = (g1.selectbox("Camera group", ["All cameras"] + sorted(groups), key="protect_wall_group")
             if groups else "All cameras")
    show_inactive = g2.toggle("Show inactive cameras", value=False, key="protect_wall_inactive")
    shown = [c for c in cameras
             if (show_inactive or c.get("is_active", 1))
             and (group == "All cameras" or c["camera_id"] in groups.get(group, []))]
    if not shown:
        st.info("No cameras to show. In LIVE, use **Add live camera**; in RECORDED, replay footage below (its "
                "simulation channel appears here). Groups and inactive cameras are managed in CONFIGURE.")
        return
    tests, loop = C.conn_tests(), st.session_state.get("protect_live_loop")
    cols = st.columns(3)
    for i, cam in enumerate(shown):
        with cols[i % 3]:
            with st.container(border=True):
                _camera_card(cam, registry_summary, tests, loop, alerts)


def _camera_card(cam, registry_summary, tests, loop, alerts) -> None:
    cid = str(cam["camera_id"])
    status, note = C.wall_status(cam, registry_summary, tests, loop)
    sim = C.camera_is_simulation(cam)
    render_html(f"{status_badge('SIMULATION' if sim else 'LIVE', 'cyan' if sim else 'neutral')} "
                f"{status_badge(status, C.STATUS_VARIANT.get(status, 'warning'))}"
                + ("" if cam.get("is_active", 1) else f" {status_badge('INACTIVE', 'neutral')}"))
    st.markdown(f"**{C.esc(cid)}** · {C.esc(cam.get('name', ''))}")
    st.caption(f"{C.esc(cam.get('location', ''))} · {note}")
    t = tests.get(cid) or {}
    if t.get("preview") is not None:
        st.image(t["preview"], caption=f"Frame from the connection test at {t.get('tested_at')} "
                                       "(in memory only; not stored, not evidence)", width="stretch")
    else:
        snap = C.latest_snapshot(cid, alerts)
        if snap:
            st.image(snap["snapshot_path"], width="stretch",
                     caption=f"Latest alert snapshot (annotated copy), pass clock {snap.get('timestamp_str')}")
        else:
            st.caption("No frame yet: test the connection or run a pass.")
    mon = registry_summary.get(cid)
    if mon:
        st.caption(f"Stream health (this session): {mon['processed']} sampled, {mon['dropped']} dropped, frozen "
                   f"streak {mon['frozen_streak']}, blackout {'yes' if mon['blackout_detected'] else 'no'}, "
                   f"reconnects {mon['reconnect_count']}.")
    else:
        st.caption("Stream health: no pass in this session.")
    if not sim:
        st.caption(f"Source: `{mask_rtsp_credentials(cam.get('rtsp_url', ''))}`")


# ================================================================ alerts, passes, links
def _important_alerts(alerts, prefs) -> None:
    st.markdown("#### Important alerts")
    minimum = prefs.get("important_min_priority", "MEDIUM")
    imp = [a for a in alerts
           if C.at_least(a.get("priority"), minimum) and a.get("rule_id") != "SYS-CONN"
           and str(a.get("status") or "").upper() not in ("RESOLVED", "FALSE_POSITIVE") and not a.get("acknowledged_at")
           and (prefs.get("important_include_simulation", True) or not C.is_sim_alert(a))]
    if not imp:
        st.caption(f"No unacknowledged alert at {minimum} or above. Thresholds are set in CONFIGURE › Alert "
                   "preferences.")
        return
    for a in imp[:6]:
        with st.container(border=True):
            st.markdown(f"**{C.esc(a.get('title'))}**")
            st.caption(f"{a.get('priority')} · {a.get('camera_id')} · "
                       f"{'SIMULATION' if C.is_sim_alert(a) else 'LIVE'} · {C.alert_kind(a)[0]} · pass clock "
                       f"{a.get('timestamp_str')} ({C.TIME_BASIS}) · {a.get('status')}")
            if st.button("Open record", key=f"mon_open_{a['alert_id']}"):
                st.session_state["protect_open_alert"] = a["alert_id"]
                st.rerun()
    if len(imp) > 6:
        st.caption(f"{len(imp) - 6} more in ALERTS & RESPONSE.")
    st.caption(C.NOT_CONFIRMED)


def _recent_activity(alerts) -> None:
    st.markdown("#### Recent monitoring passes")
    log = C.pass_log()
    if log:
        st.dataframe(pd.DataFrame(log[:6]), hide_index=True, width="stretch")
    else:
        st.caption("No pass run in this session yet.")
    st.markdown("#### Recent rule detections")
    recent = [a for a in alerts if a.get("rule_id") != "SYS-CONN"][:5]
    if not recent:
        st.caption("No rule detection recorded yet.")
        return
    st.dataframe(pd.DataFrame([{
        "Pass clock": a.get("timestamp_str"), "Camera": a.get("camera_id"), "Type": C.alert_kind(a)[0],
        "Scope": "SIMULATION" if C.is_sim_alert(a) else "LIVE", "Priority": a.get("priority"),
    } for a in recent]), hide_index=True, width="stretch")


def _quick_links() -> None:
    st.markdown("#### Quick links")
    st.page_link("ui/pages/evidence_upload.py", label="Select or create an investigation", icon=":material/folder_open:")
    st.page_link("ui/pages/repository.py", label="Case evidence library", icon=":material/inventory_2:")
    st.page_link("ui/pages/evidence_graph.py", label="Evidence graph (case)", icon=":material/hub:")
    st.caption("Cameras, rules and zones: CONFIGURE. Review and response: ALERTS & RESPONSE.")


# ================================================================ RECORDED
def _recorded_options(case_id: str) -> Dict[str, Dict[str, Any]]:
    """Case CCTV of the active investigation only, then PROTECT simulation footage. No new repository."""
    from ui import case_scope

    opts: Dict[str, Dict[str, Any]] = {}
    missing = 0
    for s in case_scope.sources(case_id, "CCTV") if case_id else []:
        fp = str(s.get("file_path") or "")
        if not (fp and Path(fp).is_file()):
            missing += 1
            continue
        opts[f"CASE EVIDENCE · {s.get('source_name') or s['source_id']} ({s['source_id']})"] = {
            "kind": "case", "path": fp, "source_id": s["source_id"], "case_id": case_id,
            "camera": s.get("camera_id") or "", "name": s.get("source_name") or s["source_id"]}
    st.session_state["protect_rec_missing"] = missing
    seen = set()
    for f in get_protect_sim_footage():
        fp = Path(str(f.get("file_path") or ""))
        if fp.is_file() and fp.suffix.lower() in VIDEO_EXT:
            seen.add(str(fp))
            opts[f"SIMULATION FOOTAGE · {f['filename']} ({f.get('camera_id')} · {float(f.get('file_size_mb') or 0):.1f} MB)"] = {
                "kind": "sim", "path": str(fp), "name": f["filename"]}
    from core import config

    folder = Path(config.PROTECT_SIMULATION_UPLOADS_DIR)
    if folder.is_dir():
        for v in sorted(folder.iterdir()):
            if v.is_file() and v.suffix.lower() in VIDEO_EXT and str(v) not in seen:
                opts[f"SIMULATION FOOTAGE · {v.name} ({SIM_CAMERA} · {v.stat().st_size / (1024 * 1024):.1f} MB)"] = {
                    "kind": "sim", "path": str(v), "name": v.name}
    return opts


def _gate_case_source(sel: Dict[str, Any], fresh: bool = False) -> bool:
    """Gatekeeper check (case scope, lifecycle, file and SHA-256) before case evidence is replayed."""
    from services.gatekeeper.gatekeeper import authorize_operation

    cache = st.session_state.setdefault("protect_rec_gate", {})
    key = f"{sel['case_id']}::{sel['source_id']}"
    if fresh or key not in cache:
        d = authorize_operation(sel["source_id"], "PROTECT_RECORDED_REPLAY", case_id=sel["case_id"])
        cache[key] = {"allowed": bool(d.allowed), "reason": d.reason, "state": d.state}
    g = cache[key]
    if not g["allowed"]:
        st.error(f"Gatekeeper refused the replay of {sel['source_id']}: {g['reason']} (state {g['state']}).")
    return g["allowed"]


def _replay_target(sel: Dict[str, Any]) -> Dict[str, str]:
    if sel["kind"] == "case":
        return {"camera_id": CASE_REPLAY_CAMERA, "camera_name": f"Replay of case evidence {sel['source_id']}",
                "location": f"Case {sel['case_id']}, recording {sel['source_id']} ({sel.get('camera') or 'camera n/a'})"}
    return {"camera_id": SIM_CAMERA, "camera_name": "Simulated CCTV Channel", "location": "Zone 1 - Main Perimeter"}


def _ensure_replay_camera() -> None:
    if not any(c["camera_id"] == CASE_REPLAY_CAMERA for c in get_protect_cameras()):
        save_protect_camera(CASE_REPLAY_CAMERA, "Simulation replay of case CCTV", "Recorded case footage",
                            "sim://cam-sim-case", is_live=0, health_status="ONLINE")


def _recorded_panel() -> None:
    from ui.state import active_investigation_id

    st.subheader("RECORDED replay (simulation sandbox)")
    st.caption("Runs the same detection, rules and alerts on recorded footage. Every alert is tagged [SIMULATION], "
               "logged to the sandbox channel and never delivered. The footage itself is read, never changed.")
    case_id = active_investigation_id()
    with st.expander("Upload Recorded CCTV Footage for Simulation", expanded=False):
        st.caption("For footage that is not case evidence. Case CCTV is listed below from the case's evidence "
                   "library and is not uploaded again.")
        up = st.file_uploader("Choose CCTV Video File (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"],
                              key="protect_sim_uploader")
        if up is not None:
            st.caption(f"Selected: **{C.esc(up.name)}** ({up.size / (1024 * 1024):.2f} MB)")
            if st.button("Save to Simulation Storage", type="primary", key="btn_save_sim_vid"):
                with st.spinner("Saving simulation footage…"):
                    try:
                        rec = save_uploaded_sim_video(up)
                    except Exception as exc:          # Gatekeeper refusal or intake error, shown not raised
                        st.error(f"Not saved: {exc}")
                    else:
                        if rec.get("exam_id"):
                            st.session_state["protect_exam_ids"] = [rec["exam_id"]]
                        st.session_state["protect_flash"] = ("success", f"Simulation footage '{up.name}' saved and "
                                                             "queued for forensic examination.")
                        st.rerun()
    if st.session_state.get("protect_exam_ids"):
        from ui.views.forensic_check_view import render_integrity_panel

        render_integrity_panel(st.session_state["protect_exam_ids"], key="protect_sim",
                               title="Forensic integrity check (simulation footage)")

    opts = _recorded_options(case_id)
    if not case_id:
        st.caption("No investigation selected: the case's CCTV evidence is listed here once one is selected "
                   "(Evidence upload).")
    elif st.session_state.get("protect_rec_missing"):
        st.caption(f"{st.session_state['protect_rec_missing']} CCTV record(s) of case {case_id} are not listed: "
                   "their file is missing on disk.")
    if not opts:
        st.info("No recorded footage available. Select an investigation with CCTV evidence, or upload simulation "
                "footage above.")
        return
    label = st.selectbox("Recorded footage to replay", list(opts), key="select_sim_feed")
    sel = opts[label]
    path = sel["path"]
    target = _replay_target(sel)
    if sel["kind"] == "case":
        st.caption(f"Case evidence of {sel['case_id']}: replayed read-only in the simulation sandbox on channel "
                   f"{CASE_REPLAY_CAMERA}. Alerts from it are simulation candidates; importing one into the case is a "
                   "separate, explicit step.")
        if not _gate_case_source(sel):
            return
    else:
        from ui.views.forensic_check_view import render_file_status

        render_file_status(path, "PROTECT", Path(path).name, key="protect_sim_sel", is_simulation=True)
    _replay_player(sel, path, target)


def _replay_player(sel, path, target) -> None:
    ss = st.session_state
    ss.setdefault("protect_sim_frame", 0)
    ss.setdefault("protect_sim_running", False)
    if ss.get("protect_sim_video_path") != path:
        ss["protect_sim_video_path"] = path
        ss["protect_sim_frame"] = 0
    cam_id = target["camera_id"]

    c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1.2, 1.5])
    with c1:
        if ss["protect_sim_running"]:
            if st.button("Pause", width="stretch", key="btn_sim_pause"):
                ss["protect_sim_running"] = False
                st.rerun()
        elif st.button("Start Replay", type="primary", width="stretch", key="btn_sim_start"):
            ss["protect_sim_running"] = True
            st.rerun()
    with c2:
        if st.button("Reset", width="stretch", key="btn_sim_reset"):
            ss["protect_sim_frame"], ss["protect_sim_running"] = 0, False
            st.rerun()
    with c3:
        if st.button("+10 s", width="stretch", key="btn_sim_step", help="Jump about 10 seconds forward (250 frames)"):
            ss["protect_sim_frame"] += 250
            st.rerun()
    with c4:
        speed = st.selectbox("Replay speed", ["1x Normal", "2x Accelerated", "5x Fast"], index=0, key="sim_speed_sel")
        step = 5 if "1x" in speed else (15 if "2x" in speed else 40)
    with c5:
        p1, p2 = st.columns(2)
        if p1.button("Quick Sweep", width="stretch", key="btn_sim_sweep", help="One bounded pass over the start of the clip"):
            _replay_pass(sel, path, target)
        if p2.button("Progressive Run", type="primary", width="stretch", key="btn_sim_prog",
                     help="Whole clip, stepwise, with a progress bar; also checks the audio track for impulses"):
            _progressive(sel, path, target, step)

    frame = extract_simulation_frame(video_path=path, target_frame_idx=ss["protect_sim_frame"], camera_id=cam_id)
    if not frame.get("success"):
        st.warning(f"Cannot read a frame from {Path(path).name}: {frame.get('error', 'unknown error')}")
        return
    cur, total = ss["protect_sim_frame"], frame["total_frames"]
    t, dur = frame["timestamp_sec"], frame["duration_sec"]
    st.caption(f"{'REPLAY RUNNING' if ss['protect_sim_running'] else 'REPLAY PAUSED'} · channel {cam_id} "
               f"(simulation) · {C.esc(Path(path).name)} · {int(t // 60):02d}:{int(t % 60):02d} / "
               f"{int(dur // 60):02d}:{int(dur % 60):02d} (frame {cur} / {total}; time from the file's frame rate)")
    v1, v2 = st.columns([3, 1])
    with v1:
        st.image(frame["frame_rgb"], caption=f"Replay frame {cur} ({t:.2f} s); active monitoring boundaries overlaid",
                 width="stretch")
    with v2:
        dets = frame.get("detections", [])
        sim_alerts = frame.get("sim_alerts", [])
        st.markdown("**Frame detections**")
        top_score = max([float(d.get("confidence", 0.0) or 0.0) for d in dets] + [0.0])
        top_risk = max([float(a.get("incident_risk_score", 0.0) or 0.0) for a in sim_alerts] + [0.0])
        st.metric("Highest detector class score", f"{top_score * 100:.0f}%" if dets else "none")
        st.metric("Heuristic risk score", f"{top_risk:.0f}/100" if sim_alerts else "none",
                  help="A hand-set triage score, not a probability.")
        st.metric("Objects in default zone", sum(1 for d in dets if d.get("in_zone")))
        st.metric("Objects in view", len(dets))
        for d in dets:
            where = "in default zone" if d.get("in_zone") else "outside zone"
            st.caption(f"• `{d['class']}` {d['confidence'] * 100:.0f}% [{d['track_id']}] — {where}")
        tracker = get_temporal_tracker()
        for d in dets:
            tl = tracker.get_confidence_timeline(d.get("track_id", ""))
            if tl and len(tl) > 1:
                steps = " → ".join(f"{s.get('timestamp_formatted', '')}: {s.get('confidence_pct', 0):.0f}%" for s in tl[-4:])
                st.caption(f"Track {d.get('track_id')} detector score over time: {steps}")
        if sim_alerts:
            st.warning(f"{len(sim_alerts)} [SIMULATION] rule candidate(s) on this frame.")
        st.caption("Class scores are YOLO scores for the object class, not confidence that an event happened.")
    if ss["protect_sim_running"]:
        if cur < total - 1:
            ss["protect_sim_frame"] = min(total - 1, cur + step)
            st.rerun()
        ss["protect_sim_running"] = False
        st.info("Replay complete: reached the end of the recording.")


def _replay_pass(sel, path, target) -> None:
    if not Path(path).exists():
        st.error(f"Footage file not found on disk: {Path(path).name}")
        return
    if sel["kind"] == "case":
        _ensure_replay_camera()
        if not _gate_case_source(sel, fresh=True):
            return
    with st.spinner(f"Running one bounded pass with {_detector_label()} and the configured rules…"):
        res = _run_pass(stream_source=path, camera_id=target["camera_id"], camera_name=target["camera_name"],
                        location=target["location"], is_simulation_mode=True)
    C.log_pass("RECORDED", target["camera_id"], sel["name"], res)
    if res.get("status") == "PASS_FAILED":
        st.session_state["protect_flash"] = ("error", f"Replay pass failed: {res['error']}")
    elif res.get("status") == "SIMULATION_FILE_UNREADABLE":
        st.session_state["protect_flash"] = ("error", f"Replay pass failed: the file could not be opened ({sel['name']}).")
    else:
        st.session_state["protect_flash"] = ("success", f"Replay pass complete: {res.get('frames_sampled', 0)} frame(s) "
                                             f"sampled, {res.get('alerts_generated', 0)} [SIMULATION] alert(s), "
                                             f"{res.get('alerts_suppressed', 0)} suppressed by the per-pass cap.")
    st.rerun()


def _progressive(sel, path, target, step) -> None:
    if not Path(path).exists():
        st.error(f"Footage file not found on disk: {Path(path).name}")
        return
    if sel["kind"] == "case":
        _ensure_replay_camera()
        if not _gate_case_source(sel, fresh=True):
            return
    bar = st.progress(0, text="Starting progressive replay…")

    def on_prog(pct, idx, total, ts, dur, n_alerts, _frame, _dets):
        bar.progress(pct, text=f"Frame {idx}/{total} ({ts:.1f}s / {dur:.1f}s) — alerts: {n_alerts}")

    try:
        res = run_progressive_simulation(video_path=path, camera_id=target["camera_id"], step_frames=step * 2,
                                         progress_callback=on_prog)
    except Exception as exc:
        res = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
    bar.empty()
    C.log_pass("RECORDED", target["camera_id"], sel["name"], res)
    if not res.get("success", True):
        st.session_state["protect_flash"] = ("error", f"Progressive replay failed: {res.get('error', 'unknown error')}")
    else:
        st.session_state["protect_flash"] = ("success", f"Progressive replay complete: {res.get('frames_analyzed', 0)} "
                                             f"frame(s) analysed, {res.get('alerts_generated', 0)} [SIMULATION] alert(s).")
    st.rerun()


# ================================================================ LIVE
def build_stream_url(scheme: str, host: str, port: int, path: str, user: str, password: str) -> str:
    """Stream URL from the guided fields; user name and password are percent-encoded."""
    host = str(host or "").strip()
    if not host:
        return ""
    cred = ""
    if user:
        cred = quote(str(user), safe="") + (":" + quote(str(password), safe="") if password else "") + "@"
    p = str(path or "").strip()
    if p and not p.startswith("/"):
        p = "/" + p
    return f"{scheme}://{cred}{host}:{int(port)}{p}"


def _fingerprint(url: str) -> str:
    return hashlib.sha256(str(url).encode("utf-8")).hexdigest()


def _result_record(res: Dict[str, Any], url: str) -> Dict[str, Any]:
    """What the session keeps from a test: never the URL itself (only a fingerprint and the masked form)."""
    meta = res.get("meta") or {}
    return {"status": res["status"], "detail": res["detail"], "tested_at": res.get("tested_at", ""),
            "masked_url": res.get("masked_url", ""), "fp": _fingerprint(url), "resolution": meta.get("resolution"),
            "fps": meta.get("fps"), "preview": meta.get("preview_rgb")}


def _show_result(r: Dict[str, Any]) -> None:
    kind = "success" if r["status"] == CONN_CONNECTED else "warning"
    extra = f" ({r['resolution']} @ {r['fps']} fps)" if r.get("resolution") else ""
    getattr(st, kind)(f"{r['status']}{extra}: {r['detail']}")
    st.caption(f"Tested {r['tested_at']} on `{r['masked_url']}`.")


def _advanced_settings() -> Dict[str, Any]:
    with st.expander("Advanced connection and monitoring settings", expanded=False):
        a1, a2, a3 = st.columns(3)
        timeout = a1.number_input("Connection timeout per step (s)", 0.5, 15.0, 3.0, 0.5, key="protect_live_timeout")
        frames = a2.number_input("Frames read per pass", 10, 1500, 150, 10, key="protect_live_frames",
                                 help="Every 5th frame is analysed.")
        passes = a3.number_input("Passes per monitoring run", 1, 50, 5, 1, key="protect_live_max_passes",
                                 help="Monitoring runs as repeated bounded passes while this page is open; there is "
                                      "no background service.")
        preview = st.checkbox("Keep a preview frame from connection tests (memory only, never stored)", value=True,
                              key="protect_live_preview")
    return {"timeout": float(timeout), "frames": int(frames), "passes": int(passes), "preview": bool(preview)}


def _live_panel(cameras) -> None:
    st.subheader("LIVE cameras (RTSP / IP)")
    st.caption("Cameras are sampled in bounded passes with bounded connection timeouts. Physical-camera compatibility "
               "has not been validated: no hardware test was executed. RTSP connections exist only in PROTECT.")
    adv = _advanced_settings()
    live = [c for c in cameras if not C.camera_is_simulation(c)]
    with st.container(border=True):
        _add_camera(adv, {c["camera_id"] for c in cameras})
    if not live:
        st.info("No live camera yet. Add one above; it appears on the camera wall after it is saved.")
        return
    with st.container(border=True):
        _camera_controls(live, adv)


def _add_camera(adv, existing_ids) -> None:
    ss = st.session_state
    if ss.pop("protect_add_cam_clear", False):
        for k in ("protect_add_cam_id", "protect_add_cam_name", "protect_add_cam_loc", "protect_add_cam_host",
                  "protect_add_cam_path", "protect_add_cam_user", "protect_add_cam_pw", "protect_add_cam_full"):
            ss.pop(k, None)
        ss.pop("protect_add_cam_result", None)
    st.markdown("##### Add live camera")
    st.caption("1. Enter the connection. 2. Test it. 3. Add it to the camera wall. The password field is never shown "
               "back; it is stored with the camera (unencrypted, as all stored camera URLs) and appears masked.")
    c1, c2, c3 = st.columns(3)
    cam_id = c1.text_input("Camera ID", key="protect_add_cam_id", placeholder="CAM-GATE-01…").strip()
    name = c2.text_input("Camera name", key="protect_add_cam_name", placeholder="Front gate…").strip()
    loc = c3.text_input("Location", key="protect_add_cam_loc", placeholder="Main entrance…").strip()
    d1, d2, d3, d4 = st.columns([1, 2, 1, 2])
    scheme = d1.selectbox("Protocol", list(SCHEMES), key="protect_add_cam_scheme")
    host = d2.text_input("Host or IP address", key="protect_add_cam_host", placeholder="192.168.1.20…").strip()
    port = d3.number_input("Port", 1, 65535, SCHEMES.get(scheme, 554), key="protect_add_cam_port",
                           help="RTSP usually 554; RTSPS 322; HTTP 80; HTTPS 443; RTMP 1935.")
    path = d4.text_input("Stream path", key="protect_add_cam_path", placeholder="/stream1…")
    e1, e2 = st.columns(2)
    user = e1.text_input("User name", key="protect_add_cam_user", autocomplete="off")
    pw = e2.text_input("Password", type="password", key="protect_add_cam_pw", autocomplete="new-password",
                       help="Never displayed after entry; shown as ****** wherever the URL appears.")
    with st.expander("Paste a full stream URL instead", expanded=False):
        full = st.text_input("Full stream URL (replaces the fields above)", type="password", key="protect_add_cam_full",
                             autocomplete="off", help="Hidden while typing, because it may contain a password.")
    url = full.strip() if full and full.strip() else build_stream_url(scheme, host, port, path, user, pw)
    st.caption(f"Stream URL (password masked): `{mask_rtsp_credentials(url)}`" if url else
               "Enter a host (or a full URL) to build the stream URL.")

    b1, b2 = st.columns(2)
    if b1.button("Test connection", key="btn_add_cam_test", disabled=not url, width="stretch"):
        with st.spinner(f"{CONN_CONNECTING}… (bounded to about {adv['timeout']:.1f} s per step)"):
            res = probe_camera_connection(url, timeout_sec=adv["timeout"], keep_frame=adv["preview"])
        ss["protect_add_cam_result"] = _result_record(res, url)
    r = ss.get("protect_add_cam_result")
    if r:
        if r["fp"] == _fingerprint(url):
            _show_result(r)
        else:
            st.caption("The connection details changed after the last test; test again before adding.")
    if b2.button("Add to camera wall", key="btn_add_cam_save", type="primary", disabled=not url, width="stretch"):
        tested = r if r and r["fp"] == _fingerprint(url) else None
        if not _CAM_ID.match(cam_id or ""):
            st.error("Not added: enter a camera ID of 2-40 letters, digits, '-' or '_' (for example CAM-GATE-01).")
        elif cam_id in existing_ids:
            st.error(f"Not added: camera {cam_id} already exists. Edit it in CONFIGURE › Cameras.")
        elif C.camera_is_simulation({"camera_id": cam_id, "rtsp_url": url}):
            st.error("Not added: IDs containing 'SIM' are reserved for simulation channels.")
        else:
            res_txt = (tested or {}).get("resolution") or "1920x1080"
            save_protect_camera(camera_id=cam_id, name=name or cam_id, location=loc or "Not specified", rtsp_url=url,
                                is_live=1, health_status=health_from_connection(tested["status"]) if tested else "NOT TESTED",
                                fps=float((tested or {}).get("fps") or 25.0), resolution=res_txt)
            if tested:
                C.conn_tests()[cam_id] = tested
            ss["protect_add_cam_clear"] = True
            ss["protect_flash"] = ("success", f"Camera {cam_id} added to the wall"
                                   + (f" (last test: {tested['status']})." if tested else " (not tested yet)."))
            st.rerun()


def _pass_message(res: Dict[str, Any]) -> str:
    status = res.get("status", "OK")
    if status == "PASS_FAILED":
        return f"The pass failed before completing: {res.get('error')}."
    if status == "STREAM_DISCONNECTED":
        return ("Stream unreachable: nothing was sampled. "
                + ("A stream-health record was added." if res.get("alerts_created")
                   else "Already recorded as disconnected; no new record."))
    if status == "STREAM_INTERRUPTED":
        return (f"Stream stopped part-way after {res.get('frames_sampled', 0)} sampled frame(s); a stream-health "
                f"record was added. Rule alerts from this pass: {res.get('alerts_generated', 0)}.")
    return (f"Pass complete: {res.get('frames_sampled', 0)} frame(s) sampled, {res.get('alerts_generated', 0)} rule "
            f"alert(s) raised, {res.get('alerts_suppressed', 0)} suppressed by the per-pass cap.")


def _camera_controls(live, adv) -> None:
    ss = st.session_state
    st.markdown("##### Test and monitor a camera")
    label = st.selectbox("Select Target IP Camera", [f"{c['camera_id']} - {c['name']}" for c in live], key="sel_rtsp_cam")
    cid = label.split(" - ")[0]
    cam = next(c for c in live if c["camera_id"] == cid)
    stored = cam.get("rtsp_url", "")
    st.caption(f"Configured stream URL: `{mask_rtsp_credentials(stored)}`")
    # Shown masked; an unchanged masked URL means the stored one (its password is never displayed).
    url = unmask_with_stored(
        st.text_input("Test Alternate RTSP Stream URL", value=mask_rtsp_credentials(stored),
                      key=f"custom_rtsp_input_{cid}",
                      help="The stored password is shown as ******. Leave it to use the stored one, or type a full "
                           "URL to test another stream (the camera's stored URL is not changed)."),
        stored)
    loop = ss.get("protect_live_loop")
    running = bool(loop and loop.get("active"))
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Check Stream Connection", key="btn_check_rtsp", width="stretch"):
        with st.spinner(f"{CONN_CONNECTING}… (bounded to about {adv['timeout']:.1f} s per step)"):
            res = probe_camera_connection(url, timeout_sec=adv["timeout"], keep_frame=adv["preview"])
        rec = _result_record(res, url)
        C.conn_tests()[cid] = rec
        if url == stored:
            save_protect_camera(camera_id=cid, name=cam["name"], location=cam["location"], rtsp_url=stored,
                                is_live=int(cam.get("is_live", 1) or 0), is_active=int(cam.get("is_active", 1) or 0),
                                health_status=health_from_connection(rec["status"]),
                                fps=float(rec.get("fps") or cam.get("fps") or 25.0),
                                resolution=rec.get("resolution") or cam.get("resolution") or "1920x1080")
        ss["protect_live_test_shown"] = cid
    if b2.button("Execute RTSP Live Sweep", type="primary", key="btn_rtsp_sweep", width="stretch",
                 help="One bounded pass: reads up to the configured number of frames, then stops."):
        with st.spinner(f"Sampling {cam['name']} and applying its rules…"):
            res = _run_pass(stream_source=url, camera_id=cid, camera_name=cam["name"], location=cam["location"],
                            max_frames_to_sample=adv["frames"], is_simulation_mode=False)
        C.log_pass("LIVE", cid, "camera stream", res)
        ss["protect_rtsp_last_sweep"] = (res.get("status", "OK"), _pass_message(res))
        st.rerun()
    if b3.button("Start Monitoring", key="btn_live_start", width="stretch", disabled=running,
                 help=f"Repeats bounded passes (up to {adv['passes']}) while this page stays open."):
        ss["protect_live_loop"] = {"active": True, "cam": cid, "url": url, "name": cam["name"],
                                   "location": cam["location"], "max": adv["passes"], "frames": adv["frames"], "done": 0}
        st.rerun()
    if b4.button("Stop Monitoring", key="btn_live_stop", width="stretch", disabled=not running):
        loop["active"] = False
        ss["protect_rtsp_last_sweep"] = ("OK", f"Monitoring stopped after {loop.get('done', 0)} pass(es).")
        st.rerun()
    if ss.get("protect_live_test_shown") == cid and C.conn_tests().get(cid):
        _show_result(C.conn_tests()[cid])
        if url != stored:
            st.caption("An alternate URL was tested; the camera's stored URL and status are unchanged.")
    if running:
        st.info(f"Monitoring {loop['cam']}: pass {loop.get('done', 0)} of {loop['max']} finished. Each pass is bounded; "
                "use Stop Monitoring to end early.")
    last = ss.get("protect_rtsp_last_sweep")
    if last:
        (st.success if last[0] == "OK" else st.warning)(last[1])


def run_pending_live_pass() -> None:
    """One bounded pass of an active monitoring run, then a rerun; called at the end of the page."""
    ss = st.session_state
    loop = ss.get("protect_live_loop")
    if not loop or not loop.get("active"):
        return
    if loop.get("done", 0) >= loop["max"]:
        loop["active"] = False
        ss["protect_rtsp_last_sweep"] = ("OK", f"Monitoring finished: {loop['done']} bounded pass(es) on {loop['cam']}.")
        st.rerun()
        return
    res = _run_pass(stream_source=loop["url"], camera_id=loop["cam"], camera_name=loop["name"],
                    location=loop["location"], max_frames_to_sample=loop["frames"], is_simulation_mode=False)
    loop["done"] = loop.get("done", 0) + 1
    C.log_pass("LIVE", loop["cam"], "camera stream (monitoring run)", res)
    msg = _pass_message(res)
    if res.get("status") in ("STREAM_DISCONNECTED", "PASS_FAILED"):
        loop["active"] = False
        msg += " Monitoring stopped."
    ss["protect_rtsp_last_sweep"] = (res.get("status", "OK"), f"Pass {loop['done']} of {loop['max']}: {msg}")
    st.rerun()
