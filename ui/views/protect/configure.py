"""PROTECT CONFIGURE: cameras, detection rules, restricted zones, monitoring schedules, camera groups and alert
preferences.

Cameras and rules use the existing `protect_cameras` and `protect_rules` tables. Camera groups and alert
preferences have no table; they are kept in a small JSON file (`common.settings_path()`, under the PROTECT
output folder), so no database schema change is needed.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from services.protect.boundary_geometry import (
    DEFAULT_BOUNDARY_COLORS,
    draw_boundaries_on_frame,
    normalize_geometry,
    validate_boundary_geometry,
)
from services.protect.nlp_rule_parser import parse_protect_instruction
from services.protect.protect_engine import (
    RULE_TYPE_HELP,
    activate_structured_rule,
    build_rule_spec_from_boundary,
    build_structured_rule,
    get_camera_preview_frame,
    list_configured_zones,
    list_supported_monitoring_capabilities,
    mask_rtsp_credentials,
    set_protect_rule_enabled,
    unmask_with_stored,
)
from storage.db_manager import (
    delete_protect_boundary,
    get_protect_alerts,
    get_protect_boundaries,
    get_protect_rules,
    get_protect_sim_footage,
    save_protect_boundary,
    save_protect_camera,
    set_protect_boundary_enabled,
)
from ui.views.protect import common as C


def render_configure(cameras: List[Dict[str, Any]], settings: Dict[str, Any]) -> None:
    st.caption("Settings for cameras, rules and monitoring boundaries. Rules are applied by every pass (RECORDED replay and LIVE) "
               "on the camera they target.")
    t_cam, t_rules, t_zones, t_sched, t_groups, t_prefs = st.tabs(
        ["Cameras", "Detection rules", "Monitoring Zones", "Monitoring schedules", "Camera groups", "Alert preferences"],
        key="protect_configure_subtab",
    )
    rules = get_protect_rules()
    with t_cam:
        _cameras(cameras)
    with t_rules:
        _rules(rules, cameras)
    with t_zones:
        _zones(rules, cameras)
    with t_sched:
        _schedules(rules)
    with t_groups:
        _groups(cameras, settings)
    with t_prefs:
        _preferences(settings)


# ---------------------------------------------------------------- cameras
def _cameras(cameras) -> None:
    st.subheader("Camera management")
    if not cameras:
        st.info("No cameras configured. Add a live camera in MONITOR (LIVE mode); simulation channels appear after "
                "their first replay.")
        return
    st.dataframe(pd.DataFrame([{
        "Camera ID": c["camera_id"], "Name": c["name"], "Location": c["location"],
        "Kind": "SIMULATION" if C.camera_is_simulation(c) else "LIVE", "Stored status": c.get("health_status"),
        "Active": "yes" if c.get("is_active", 1) else "no", "Stream URL (masked)": mask_rtsp_credentials(c.get("rtsp_url", "")),
    } for c in cameras]), hide_index=True, width="stretch")
    live = [c for c in cameras if not C.camera_is_simulation(c)]
    if not live:
        return
    with st.form("protect_cfg_camera_form"):
        st.markdown("**Edit a live camera**")
        cid = st.selectbox("Camera", [c["camera_id"] for c in live], key="cfg_cam_sel")
        cam = next(c for c in live if c["camera_id"] == cid)
        e1, e2 = st.columns(2)
        name = e1.text_input("Name", value=cam["name"], key="cfg_cam_name")
        loc = e2.text_input("Location", value=cam["location"], key="cfg_cam_loc")
        url_in = st.text_input("Stream URL", value=mask_rtsp_credentials(cam.get("rtsp_url", "")), key="cfg_cam_url",
                               help="The stored password is shown as ******. Leave it unchanged to keep the stored one.")
        active = st.checkbox("Active (shown on the camera wall)", value=bool(cam.get("is_active", 1)), key="cfg_cam_active")
        st.caption("A form keeps its fields until saved: choose the camera, then edit. Cameras are deactivated rather "
                   "than deleted, because alerts and rules refer to them.")
        if st.form_submit_button("Save Camera"):
            stored = cam.get("rtsp_url", "")
            url = unmask_with_stored(url_in, stored)
            changed = url != stored
            save_protect_camera(camera_id=cid, name=name.strip() or cid, location=loc.strip() or "Not specified",
                                rtsp_url=url, is_live=int(cam.get("is_live", 1) or 0), is_active=int(active),
                                health_status="NOT TESTED" if changed else cam.get("health_status", "NOT TESTED"),
                                fps=float(cam.get("fps") or 25.0), resolution=cam.get("resolution") or "1920x1080")
            if changed:
                C.conn_tests().pop(cid, None)
            st.session_state["protect_flash"] = ("success", f"Camera {cid} saved" + (" (URL changed: status reset to "
                                                 "not tested)." if changed else "."))
            st.rerun()


# ---------------------------------------------------------------- rules (manual + NLP convergence)
def _rule_source_label(rule: Dict[str, Any]) -> str:
    params = _params(rule)
    meta = params.get("_rule_meta") if isinstance(params.get("_rule_meta"), dict) else {}
    return "NLP" if meta.get("source_mode") == "nlp" else "Manual"


def _rules(rules, cameras) -> None:
    st.subheader("Active Security Rules & Detection Boundaries")
    if rules:
        st.dataframe(pd.DataFrame([{
            "Rule ID": r["rule_id"],
            "Camera ID": r["camera_id"],
            "Rule Name": r["name"],
            "Type": r["rule_type"],
            "Source": _rule_source_label(r),
            "Priority": r["priority"],
            "Parameters": r["parameters_json"],
            "Active": "yes" if r.get("is_enabled", 1) else "no",
        } for r in rules]), width="stretch", hide_index=True)

        with st.expander("Enable / Disable Existing Rule", expanded=False):
            tc1, tc2, tc3 = st.columns([2, 1, 1])
            tog_rid = tc1.selectbox(
                "Select rule to toggle",
                [r["rule_id"] for r in rules],
                key="cfg_toggle_rule_id",
            )
            cur_rule = next((r for r in rules if r["rule_id"] == tog_rid), None)
            cur_enabled = bool(cur_rule.get("is_enabled", 1)) if cur_rule else True
            tc2.caption(f"Current state: {'Enabled' if cur_enabled else 'Disabled'}")
            btn_label = "Disable Rule" if cur_enabled else "Enable Rule"
            if tc3.button(btn_label, key="btn_cfg_toggle_rule"):
                set_protect_rule_enabled(tog_rid, not cur_enabled)
                st.session_state["protect_flash"] = (
                    "success",
                    f"Rule {tog_rid} {'disabled' if cur_enabled else 'enabled'}.",
                )
                st.rerun()
    else:
        st.info("No security rules configured yet. Use Method 1 (Manual) or Method 2 (Natural-Language) below.")

    st.caption("Rules are heuristics on detector output. No rule has a measured precision or recall.")
    st.markdown("**What would you like to monitor?** Configure rules manually or describe a monitoring policy in plain English (both produce the same structured rule format and require your confirmation).")

    # --- Method 2: Natural-Language Rule Assistant ---
    with st.expander("Method 2: Natural-Language Rule Assistant (Offline Interpreter)", expanded=True):
        st.caption(
            "Purely local offline rule interpreter. Interprets your instruction into a structured PROTECT rule "
            "and never activates it until you review and confirm."
        )
        ex1, ex2, ex3 = st.columns(3)
        if ex1.button("Example: Restricted lab after 6 PM", key="nlp_ex_1"):
            st.session_state["nlp_rule_input"] = "Alert me whenever a person enters the restricted laboratory after 6 PM."
            st.session_state.pop("nlp_parsed_rule", None)
        if ex2.button("Example: Vehicle parking > 10 min", key="nlp_ex_2"):
            st.session_state["nlp_rule_input"] = "Notify me if a vehicle remains in the parking area for more than ten minutes."
            st.session_state.pop("nlp_parsed_rule", None)
        if ex3.button("Example: Crowd > 6 people", key="nlp_ex_3"):
            st.session_state["nlp_rule_input"] = "Alert me if more than 6 people gather at the entrance."
            st.session_state.pop("nlp_parsed_rule", None)

        nc1, nc2 = st.columns(2)
        cam_opts = ["(Auto-detect from instruction)"] + [c["camera_id"] for c in cameras]
        nlp_cam_sel = nc1.selectbox("Optional Target Camera Hint", cam_opts, key="nlp_cam_override")
        nlp_prio_sel = nc2.selectbox(
            "Optional Priority Override",
            ["(Auto)", "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"],
            key="nlp_prio_override",
        )
        nlp_text = st.text_area(
            "Describe what you would like to monitor",
            key="nlp_rule_input",
            placeholder="e.g. Alert me whenever a person enters the restricted laboratory after 6 PM.",
        )

        if st.button("Interpret Instruction", key="btn_nlp_interpret"):
            cam_hint = None if str(nlp_cam_sel).startswith("(") else str(nlp_cam_sel)
            prio_hint = None if str(nlp_prio_sel).startswith("(") else str(nlp_prio_sel)
            st.session_state["nlp_parsed_rule"] = parse_protect_instruction(
                nlp_text,
                cameras=cameras,
                existing_rules=rules,
                selected_camera_id=cam_hint,
                priority_override=prio_hint,
            )

        parsed_nlp = st.session_state.get("nlp_parsed_rule")
        if isinstance(parsed_nlp, dict):
            st.markdown("**Interpreted Rule Breakdown**")
            s1, s2, s3 = st.columns(3)
            s1.markdown(
                f"- **Event:** {parsed_nlp.get('event_label') or 'Unknown'} (`{parsed_nlp.get('rule_type') or 'UNSUPPORTED'}`)\n"
                f"- **Object / Subject:** {', '.join(parsed_nlp.get('target_classes') or []) or 'none'}"
            )
            s2.markdown(
                f"- **Camera:** `{parsed_nlp.get('camera_id') or 'unresolved'}`\n"
                f"- **Zone / Location:** {parsed_nlp.get('zone_name') or 'not specified'}"
            )
            dwell_txt = (
                f"{parsed_nlp.get('dwell_sec')}s"
                if parsed_nlp.get("rule_type") in ("ZONE_INTRUSION", "DWELL_ZONE", "SCHEDULE_ENTRY", "ABANDONED_OBJECT")
                else (f"threshold={parsed_nlp.get('threshold')}" if parsed_nlp.get("threshold") else "none")
            )
            dir_txt = f" | **Direction:** `{parsed_nlp.get('direction_mode')}`" if parsed_nlp.get("direction_mode") else ""
            s3.markdown(
                f"- **Schedule:** {parsed_nlp.get('schedule_label') or 'All Day'}\n"
                f"- **Duration / Threshold:** {dwell_txt} | **Priority:** `{parsed_nlp.get('priority')}`{dir_txt}"
            )

            for msg in parsed_nlp.get("unsupported_reasons") or []:
                st.error(f"Unsupported capability: {msg}")
            for msg in parsed_nlp.get("ambiguities") or []:
                st.warning(f"Ambiguity requires clarification: {msg}")
            for msg in parsed_nlp.get("validation_errors") or []:
                if msg not in (parsed_nlp.get("unsupported_reasons") or []) and msg not in (parsed_nlp.get("ambiguities") or []):
                    st.error(msg)
            for msg in parsed_nlp.get("notes") or []:
                st.info(msg)

            st.caption("Generated Structured Rule Preview (review before approving):")
            preview_payload = {
                "rule_id": parsed_nlp.get("rule_id"),
                "camera_id": parsed_nlp.get("camera_id"),
                "name": parsed_nlp.get("name"),
                "rule_type": parsed_nlp.get("rule_type"),
                "priority": parsed_nlp.get("priority"),
                "parameters": parsed_nlp.get("parameters"),
                "source_mode": "nlp",
                "operator_approved": False,
            }
            st.json(preview_payload, expanded=False)

            is_ready = bool(parsed_nlp.get("is_valid"))
            approve_chk = st.checkbox(
                "I confirm this structured rule matches my monitoring intent and approve activating it.",
                value=False,
                key="nlp_approve_chk",
                disabled=not is_ready,
            )
            if st.button(
                "Approve & Activate Rule",
                key="btn_nlp_activate",
                type="primary",
                disabled=not (is_ready and approve_chk),
            ):
                try:
                    saved = activate_structured_rule(
                        parsed_nlp,
                        operator_approved=bool(approve_chk),
                        approved_by=C.operator_name(),
                        cameras=cameras,
                        rules=rules,
                    )
                except ValueError as exc:
                    st.error(f"Activation refused: {exc}")
                else:
                    st.session_state.pop("nlp_parsed_rule", None)
                    st.session_state["protect_flash"] = (
                        "success",
                        f"Activated NLP rule {saved['rule_id']} on {saved['camera_id']}.",
                    )
                    st.rerun()

    caps = list_supported_monitoring_capabilities(cameras, rules)
    with st.expander("Supported monitoring capabilities & schedule presets", expanded=False):
        st.caption(
            f"Supported COCO subjects: {', '.join(caps['supported_object_classes'])}. "
            f"Schedule presets: {', '.join(caps['schedule_presets'].keys())}."
        )

    # --- Method 1: Manual Configuration (preserved existing form labels, keys & clean JSON output) ---
    with st.expander("Configure New Security Rule", expanded=False):
        zones_avail = list_configured_zones(cameras, rules)
        poly_zones = [z for z in zones_avail if z.get("zone_coords")]
        if poly_zones:
            zc1, zc2 = st.columns([3, 1])
            preset_labels = [f"{z['zone_name']} ({z['camera_id']} · {z['rule_id']})" for z in poly_zones]
            sel_preset = zc1.selectbox("Load configured zone coordinates (optional)", preset_labels, key="cfg_zone_preset_sel")
            if zc2.button("Copy Zone Points", key="btn_copy_zone_preset"):
                chosen_z = poly_zones[preset_labels.index(sel_preset)]
                st.session_state["rule_zone_text"] = "; ".join(f"{x},{y}" for x, y in chosen_z["zone_coords"])
                st.info(f"Copied coordinates from {chosen_z['zone_name']} into Zone points below.")

        with st.form("new_rule_form"):
            rf_c1, rf_c2 = st.columns(2)
            with rf_c1:
                new_r_id = st.text_input("Rule ID", value=f"RULE-{len(rules)+1:02d}")
                new_cam_id = st.selectbox("Target Camera", [c["camera_id"] for c in cameras])
                new_name = st.text_input("Rule Name", placeholder="e.g. Backyard Intrusion After Midnight…")
            with rf_c2:
                # Only rule types the stream pass applies (LINE_CROSS and ACOUSTIC_IMPULSE rules had no effect:
                # acoustic alerts come from measured impulses in the simulation replay and need no rule).
                new_type = st.selectbox("Rule Trigger Type", list(RULE_TYPE_HELP), format_func=lambda k: k,
                                        help="\n".join(f"{k}: {v}" for k, v in RULE_TYPE_HELP.items()))
                new_prio = st.selectbox("Alert Priority", ["HIGH", "MEDIUM", "INFORMATIONAL"])
            # A form does not redraw until it is submitted, so every type's fields are shown; only the ones the
            # chosen type uses are saved (see RULE_TYPE_HELP).
            st.caption("Rule parameters (only those used by the chosen type are saved)")
            pf1, pf2, pf3 = st.columns(3)
            zone_text = pf1.text_area("Zone points (x,y; x,y; ...) - zone rules", value="50,50; 400,50; 400,300; 50,300",
                                      key="rule_zone_text", help="Pixels of the camera image, at least 3 points.")
            target_classes = pf1.multiselect("Object classes - zone / schedule rules",
                                             ["person", "car", "motorcycle", "bicycle", "truck", "bus", "backpack", "handbag",
                                              "suitcase"], default=["person"], key="rule_classes")
            use_zone = pf1.checkbox(
                "Restrict schedule to zone polygon (SCHEDULE_ENTRY only)",
                value=False,
                key="rule_sched_use_zone",
            )
            dwell = pf2.number_input("Dwell before alert (s, 0 = first frame)", 0.0, 600.0, 0.0, 0.5, key="rule_dwell")
            start_h = pf2.number_input("Schedule start hour", 0, 23, 22, key="rule_start_h")
            end_h = pf2.number_input("Schedule end hour", 0, 23, 6, key="rule_end_h")
            crowd = pf3.number_input("Crowd threshold (people)", 2, 200, 4, key="rule_crowd")
            unattended = pf3.number_input("Unattended object after (s)", 1.0, 3600.0, 10.0, 1.0, key="rule_unattended")
            new_params = st.text_area("Parameters JSON", value="", key="rule_params_json",
                                      help="Advanced, optional: a JSON object here replaces the fields above.")

            st.caption(f"{new_type}: {RULE_TYPE_HELP.get(new_type, '')}")
            if st.form_submit_button("Save Rule", type="primary"):
                try:
                    if (new_params or "").strip():
                        parsed = json.loads(new_params)
                        if not isinstance(parsed, dict):
                            raise ValueError("the parameters must be a JSON object")
                        spec = build_structured_rule(
                            rule_id=new_r_id,
                            camera_id=new_cam_id or "",
                            name=new_name,
                            rule_type=new_type,
                            priority=new_prio,
                            parameters=parsed,
                            source_mode="manual",
                            operator_approved=True,
                        )
                    else:
                        spec = build_structured_rule(
                            rule_id=new_r_id,
                            camera_id=new_cam_id or "",
                            name=new_name,
                            rule_type=new_type,
                            priority=new_prio,
                            fields={
                                "zone_text": zone_text,
                                "line_text": zone_text if new_type == "VIRTUAL_TRIPWIRE" else "",
                                "target_classes": target_classes,
                                "dwell_sec": dwell,
                                "start_hour": start_h,
                                "end_hour": end_h,
                                "threshold": crowd,
                                "threshold_sec": unattended,
                                "use_zone": bool(use_zone),
                            },
                            source_mode="manual",
                            operator_approved=True,
                            include_optional_zone=bool(use_zone),
                        )
                except ValueError as exc:      # json.JSONDecodeError is a ValueError
                    what = "invalid parameters JSON" if (new_params or "").strip() else "invalid parameters"
                    st.error(f"Not saved: {what} ({exc}). A malformed stored rule would be skipped by every "
                             "pass on this camera, so it would never raise an alert.")
                else:
                    if not new_cam_id:
                        st.error("Not saved: there is no camera to attach the rule to. Add a camera first.")
                    else:
                        try:
                            activate_structured_rule(
                                spec,
                                operator_approved=True,
                                approved_by=C.operator_name(),
                                cameras=cameras,
                                rules=rules,
                            )
                        except ValueError as exc:
                            st.error(f"Not saved: invalid parameters ({exc}).")
                        else:
                            st.success(f"Configured security rule {new_r_id}!")
                            st.rerun()


def _params(r) -> Dict[str, Any]:
    try:
        p = json.loads(r.get("parameters_json") or "{}")
        return p if isinstance(p, dict) else {}
    except ValueError:
        return {}


# ---------------------------------------------------------------- monitoring zones (interactive boundaries)
def _default_norm_geom(btype: str) -> List[List[float]]:
    if btype == "VIRTUAL_TRIPWIRE":
        return [[0.18, 0.52], [0.82, 0.52]]
    if btype == "DWELL_ZONE":
        return [[0.24, 0.28], [0.76, 0.28], [0.76, 0.80], [0.24, 0.80]]
    return [[0.20, 0.22], [0.78, 0.22], [0.78, 0.78], [0.20, 0.78]]


def _format_geom_text(geom: Any) -> str:
    if not isinstance(geom, list):
        return ""
    return "; ".join(f"{float(p[0]):.4f},{float(p[1]):.4f}" for p in geom if isinstance(p, (list, tuple)) and len(p) == 2)


def _parse_geom_text(raw_text: str, btype: str, frame_w: int, frame_h: int) -> List[List[float]]:
    parts = [seg.strip() for seg in str(raw_text or "").replace("\n", ";").split(";") if seg.strip()]
    pts: List[List[float]] = []
    for seg in parts:
        vals = [v.strip() for v in seg.split(",")]
        if len(vals) != 2:
            raise ValueError(f"Coordinate '{seg}' must have 'x,y' format.")
        pts.append([float(vals[0]), float(vals[1])])
    norm_pts = normalize_geometry(pts, max(1, frame_w), max(1, frame_h))
    geom_type = "POLYGON_ZONE" if btype == "DWELL_ZONE" else btype
    validate_boundary_geometry(geom_type, norm_pts, require_normalized=True)
    return [[round(float(x), 6), round(float(y), 6)] for x, y in norm_pts]


def _preview_video_options(camera_id: str) -> Dict[str, str]:
    opts: Dict[str, str] = {"(Latest snapshot / calibrated grid)": ""}
    try:
        from core import config
        from ui import case_scope
        from ui.state import active_investigation_id

        case_id = active_investigation_id()
        if case_id:
            for s in case_scope.sources(case_id, "CCTV"):
                fp = str(s.get("file_path") or "")
                if fp and Path(fp).is_file():
                    opts[f"CASE CCTV · {s.get('source_name') or s['source_id']}"] = fp
        for f in get_protect_sim_footage():
            fp = str(f.get("file_path") or "")
            if fp and Path(fp).is_file():
                lbl = f"RECORDED · {f.get('filename') or Path(fp).name} ({f.get('camera_id') or camera_id})"
                opts[lbl] = fp
        folder = Path(config.PROTECT_SIMULATION_UPLOADS_DIR)
        if folder.is_dir():
            seen = set(opts.values())
            for v in sorted(folder.iterdir()):
                if v.is_file() and v.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv") and str(v) not in seen:
                    opts[f"RECORDED · {v.name}"] = str(v)
    except Exception:
        pass
    return opts


def _zones(rules: List[Dict[str, Any]], cameras: List[Dict[str, Any]] | None = None) -> None:
    import cv2

    from ui.components_boundary import make_fallback_preview_frame, render_boundary_editor, sanitize_normalized_geometry

    cams = cameras or []
    st.subheader("Monitoring Zones & Visual Boundaries")
    st.caption(
        "Create and manage normalized (0.0-1.0) Polygon Monitoring Zones, Virtual Tripwires, and Dwell-Time Zones "
        "in image-plane coordinates. Attach saved boundaries to approved monitoring rules so detections reach Alert Centre."
    )

    if not cams:
        st.info("No cameras configured yet. Add a camera in MONITOR or CONFIGURE first.")
        return

    cam_ids = [str(c["camera_id"]) for c in cams]
    cam_map = {str(c["camera_id"]): c for c in cams}
    sel_cam = st.selectbox(
        "Select Camera",
        cam_ids,
        format_func=lambda cid: f"{cid} - {cam_map[cid].get('name') or cid} ({'SIMULATION' if C.camera_is_simulation(cam_map[cid]) else 'LIVE'})",
        key="mz_cam_select",
    )
    cam_obj = cam_map[sel_cam]
    mode_tag = "RECORDED / SIMULATION" if C.camera_is_simulation(cam_obj) else "CONFIGURED CAMERA (PREVIEW FROM SNAPSHOT / RECORDING)"

    cam_boundaries = get_protect_boundaries(camera_id=sel_cam)
    bnd_map = {str(b["boundary_id"]): b for b in cam_boundaries}

    # Preview source selection (never mislabelled as live RTSP)
    vid_opts = _preview_video_options(sel_cam)
    p1, p2 = st.columns([3, 1])
    sel_vid_lbl = p1.selectbox("Camera Preview Source", list(vid_opts.keys()), key="mz_preview_src")
    sel_vid_path = vid_opts.get(sel_vid_lbl, "")
    frame_idx = int(p2.number_input("Preview Frame", min_value=0, max_value=100000, value=0, step=15, key="mz_preview_frame"))

    preview_bgr, src_note, is_real_frame = get_camera_preview_frame(
        sel_cam,
        video_path=sel_vid_path or None,
        frame_idx=frame_idx,
        alerts=get_protect_alerts(camera_id=sel_cam, exclude_test=True),
    )
    if preview_bgr is None:
        preview_bgr = make_fallback_preview_frame(
            width=640,
            height=360,
            title=f"{sel_cam} - CALIBRATED 16:9 GRID",
            subtitle=f"{cam_obj.get('location') or cam_obj.get('name') or sel_cam} (no snapshot on disk yet)",
        )
    frame_h, frame_w = preview_bgr.shape[:2]
    st.caption(f"Preview source [{mode_tag}]: {src_note} ({frame_w}x{frame_h}px).")

    # Choose create vs edit existing boundary
    edit_opts = ["+ Create New Boundary"] + [str(b["boundary_id"]) for b in cam_boundaries]
    sel_bnd_opt = st.selectbox(
        "Boundary Action",
        edit_opts,
        format_func=lambda opt: (
            "+ Create New Boundary"
            if opt == "+ Create New Boundary"
            else f"Edit: {bnd_map[opt]['name']} ({bnd_map[opt]['boundary_type']} · {'ACTIVE' if bnd_map[opt].get('is_enabled', 1) else 'INACTIVE'})"
        ),
        key="mz_edit_select",
    )
    editing_bid = "" if sel_bnd_opt == "+ Create New Boundary" else sel_bnd_opt
    editing_bnd = bnd_map.get(editing_bid)

    load_token = f"{sel_cam}::{editing_bid or 'NEW'}"
    if st.session_state.get("mz_loaded_token") != load_token:
        st.session_state["mz_loaded_token"] = load_token
        if editing_bnd:
            st.session_state["mz_btype"] = editing_bnd["boundary_type"]
            st.session_state["mz_name"] = editing_bnd["name"]
            st.session_state["mz_desc"] = editing_bnd.get("description") or ""
            st.session_state["mz_dir"] = editing_bnd.get("direction_mode") or "BOTH"
            st.session_state["mz_dwell"] = max(1.0, float(editing_bnd.get("dwell_threshold_sec") or 10.0))
            st.session_state["mz_poly_dwell"] = max(0.0, float(editing_bnd.get("dwell_threshold_sec") or 0.0))
            st.session_state["mz_cooldown"] = float(editing_bnd.get("cooldown_sec") if editing_bnd.get("cooldown_sec") is not None else 5.0)
            st.session_state["mz_classes"] = list(editing_bnd.get("target_classes") or ["person"])
            st.session_state["mz_prio"] = str(editing_bnd.get("priority") or "MEDIUM").upper()
            st.session_state["mz_enabled"] = bool(editing_bnd.get("is_enabled", 1))
            st.session_state["mz_geom"] = sanitize_normalized_geometry(editing_bnd.get("geometry") or _default_norm_geom(editing_bnd["boundary_type"]), boundary_type=editing_bnd["boundary_type"])
            st.session_state["mz_coords_text"] = _format_geom_text(st.session_state["mz_geom"])
        else:
            st.session_state.setdefault("mz_btype", "POLYGON_ZONE")
            cur_t = st.session_state["mz_btype"]
            st.session_state["mz_name"] = ""
            st.session_state["mz_desc"] = ""
            st.session_state["mz_dir"] = "A_TO_B" if cur_t == "VIRTUAL_TRIPWIRE" else ("DWELL" if cur_t == "DWELL_ZONE" else "ENTER")
            st.session_state["mz_dwell"] = 10.0
            st.session_state["mz_poly_dwell"] = 0.0
            st.session_state["mz_cooldown"] = 5.0
            st.session_state["mz_classes"] = ["person"]
            st.session_state["mz_prio"] = "HIGH" if cur_t == "VIRTUAL_TRIPWIRE" else "MEDIUM"
            st.session_state["mz_enabled"] = True
            st.session_state["mz_geom"] = _default_norm_geom(cur_t)
            st.session_state["mz_coords_text"] = _format_geom_text(st.session_state["mz_geom"])
        st.session_state.pop("mz_last_canvas_rev", None)

    c_left, c_right = st.columns([1.45, 1.0])
    with c_left:
        btype = st.selectbox(
            "Boundary Type",
            ["POLYGON_ZONE", "VIRTUAL_TRIPWIRE", "DWELL_ZONE"],
            format_func=lambda t: {
                "POLYGON_ZONE": "Polygon Monitoring Zone (Entry / Exit / Both)",
                "VIRTUAL_TRIPWIRE": "Virtual Tripwire (Directional 2-Point Line)",
                "DWELL_ZONE": "Dwell-Time Monitoring Zone (Polygon + Seconds)",
            }[t],
            key="mz_btype",
        )
        # Keep default geometry valid when switching between 2-point line and >=3-point polygon
        cur_geom = st.session_state.get("mz_geom") or _default_norm_geom(btype)
        if btype == "VIRTUAL_TRIPWIRE" and len(cur_geom) != 2:
            cur_geom = _default_norm_geom("VIRTUAL_TRIPWIRE")
            st.session_state["mz_geom"] = cur_geom
            st.session_state["mz_coords_text"] = _format_geom_text(cur_geom)
        elif btype in ("POLYGON_ZONE", "DWELL_ZONE") and len(cur_geom) < 3:
            cur_geom = _default_norm_geom(btype)
            st.session_state["mz_geom"] = cur_geom
            st.session_state["mz_coords_text"] = _format_geom_text(cur_geom)

        if btype == "POLYGON_ZONE":
            dir_opts = ["ENTER", "EXIT", "BOTH"]
            if st.session_state.get("mz_dir") not in dir_opts:
                st.session_state["mz_dir"] = "ENTER"
            dir_mode = st.selectbox("Polygon Trigger Direction", dir_opts, key="mz_dir")
        elif btype == "VIRTUAL_TRIPWIRE":
            dir_opts = ["A_TO_B", "B_TO_A", "BOTH"]
            if st.session_state.get("mz_dir") not in dir_opts:
                st.session_state["mz_dir"] = "A_TO_B"
            dir_mode = st.selectbox(
                "Tripwire Crossing Direction",
                dir_opts,
                format_func=lambda d: {"A_TO_B": "A -> B (Inbound / Normal Arrow)", "B_TO_A": "B -> A (Outbound / Reverse)", "BOTH": "Both Directions"}[d],
                key="mz_dir",
            )
        else:
            st.session_state["mz_dir"] = "DWELL"
            dir_mode = "DWELL"

        canvas_val = render_boundary_editor(
            camera_id=sel_cam,
            preview_bgr=preview_bgr,
            boundary_type=btype,
            direction_mode=dir_mode,
            active_geometry=st.session_state.get("mz_geom") or cur_geom,
            saved_boundaries=cam_boundaries,
            dwell_threshold_sec=float(st.session_state.get("mz_dwell", 10.0) or 10.0),
            highlight_id=editing_bid or None,
            key=f"mz_canvas_{sel_cam}_{editing_bid or 'new'}",
        )
        if isinstance(canvas_val, dict) and canvas_val.get("camera_id") == sel_cam:
            rev = canvas_val.get("revision")
            if rev != st.session_state.get("mz_last_canvas_rev"):
                if canvas_val.get("action") == "clear":
                    st.session_state["mz_last_canvas_rev"] = rev
                    st.session_state["mz_geom"] = []
                    st.session_state["mz_coords_text"] = ""
                elif canvas_val.get("geometry"):
                    st.session_state["mz_last_canvas_rev"] = rev
                    st.session_state["mz_geom"] = sanitize_normalized_geometry(canvas_val["geometry"], boundary_type=btype)
                    st.session_state["mz_coords_text"] = _format_geom_text(st.session_state["mz_geom"])

        coord_str = st.text_input(
            "Coordinates (normalized 0..1 or pixel `x,y; x,y; ...`)",
            key="mz_coords_text",
            help="Synchronized with canvas clicks/drags. Normalized [0..1] stays resolution-independent across preview sizes.",
        )
        b_col1, b_col2 = st.columns(2)
        if b_col1.button("Apply Coordinate Text", key="mz_apply_coords"):
            try:
                parsed_norm = _parse_geom_text(coord_str, btype, frame_w, frame_h)
            except ValueError as exc:
                st.error(f"Invalid coordinates: {exc}")
            else:
                st.session_state["mz_geom"] = parsed_norm
                st.session_state["mz_coords_text"] = _format_geom_text(parsed_norm)
                st.rerun()
        if b_col2.button("Reset Default Shape", key="mz_reset_shape"):
            st.session_state["mz_geom"] = _default_norm_geom(btype)
            st.session_state["mz_coords_text"] = _format_geom_text(st.session_state["mz_geom"])
            st.rerun()

    with c_right:
        st.markdown("**Boundary Behavior & Persistence**")
        b_name = st.text_input("Boundary Name", key="mz_name", placeholder="e.g. Restricted Lab Doorway")
        b_desc = st.text_area("Description / Purpose", key="mz_desc", height=72, placeholder="Optional note explaining why this zone/line is monitored...")
        if btype == "DWELL_ZONE":
            b_dwell = float(st.number_input("Dwell Threshold (seconds)", min_value=1.0, max_value=3600.0, step=1.0, key="mz_dwell"))
        elif btype == "POLYGON_ZONE":
            b_dwell = float(st.number_input("Optional Min Dwell Inside (seconds, 0 = immediate)", min_value=0.0, max_value=3600.0, step=1.0, key="mz_poly_dwell"))
        else:
            b_dwell = 0.0
        b_classes = st.multiselect(
            "Target Object Classes",
            ["person", "car", "motorcycle", "bicycle", "truck", "bus", "backpack", "handbag", "suitcase"],
            key="mz_classes",
        )
        m1, m2 = st.columns(2)
        b_cooldown = float(m1.number_input("Duplicate Cooldown (s)", min_value=0.0, max_value=300.0, step=1.0, key="mz_cooldown"))
        b_prio = m2.selectbox("Default Priority", ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"], key="mz_prio")
        b_enabled = st.checkbox("Active (enabled)", key="mz_enabled")

        if st.button("Save Boundary", type="primary", key="mz_save_boundary", width="stretch"):
            try:
                norm_pts = _parse_geom_text(st.session_state.get("mz_coords_text") or coord_str, btype, frame_w, frame_h)
                if not b_name.strip():
                    raise ValueError("Boundary name is required.")
                if not b_classes:
                    raise ValueError("Select at least one target object class.")
                validate_boundary_geometry(
                    btype,
                    norm_pts,
                    direction_mode=dir_mode,
                    dwell_threshold_sec=b_dwell,
                    require_normalized=True,
                )
            except ValueError as exc:
                st.error(f"Cannot save boundary: {exc}")
            else:
                new_bid = editing_bid or f"BND-{btype[:2]}-{sel_cam[-4:].upper()}-{uuid.uuid4().hex[:6].upper()}"
                eff_dwell = b_dwell if btype != "VIRTUAL_TRIPWIRE" else 0.0
                linked_rid = str(editing_bnd.get("rule_id") or "") if editing_bnd else ""
                reapproval_required = False
                if editing_bnd and linked_rid:
                    structural_changed = (
                        str(editing_bnd.get("boundary_type") or "") != btype
                        or editing_bnd.get("geometry") != norm_pts
                        or str(editing_bnd.get("direction_mode") or "BOTH") != dir_mode
                        or abs(float(editing_bnd.get("dwell_threshold_sec") or 0.0) - eff_dwell) > 1e-6
                        or list(editing_bnd.get("target_classes") or []) != list(b_classes)
                        or abs(float(editing_bnd.get("cooldown_sec") if editing_bnd.get("cooldown_sec") is not None else 5.0) - b_cooldown) > 1e-6
                    )
                    if structural_changed:
                        set_protect_rule_enabled(linked_rid, False)
                        linked_rid = ""
                        reapproval_required = True
                save_protect_boundary(
                    boundary_id=new_bid,
                    camera_id=sel_cam,
                    name=b_name.strip(),
                    boundary_type=btype,
                    geometry=norm_pts,
                    direction_mode=dir_mode,
                    dwell_threshold_sec=eff_dwell,
                    target_classes=b_classes,
                    cooldown_sec=b_cooldown,
                    priority=b_prio,
                    color_hex=DEFAULT_BOUNDARY_COLORS.get(btype, "#38BDF8"),
                    description=b_desc.strip(),
                    is_enabled=1 if b_enabled else 0,
                    source_mode="manual",
                    rule_id=linked_rid,
                )
                st.session_state["mz_loaded_token"] = ""
                if reapproval_required:
                    st.session_state["protect_flash"] = (
                        "warning",
                        f"Updated {btype} boundary '{b_name.strip()}' ({new_bid}); previously linked rule was disabled until re-approved below.",
                    )
                else:
                    st.session_state["protect_flash"] = ("success", f"Saved {btype} boundary '{b_name.strip()}' ({new_bid}) on {sel_cam}.")
                st.rerun()

    st.markdown("---")
    st.markdown(f"**Saved Monitoring Boundaries on `{sel_cam}`** ({len(cam_boundaries)})")
    if cam_boundaries:
        ov1, ov2 = st.columns([1.2, 1.3])
        with ov1:
            composite_bgr = draw_boundaries_on_frame(preview_bgr, cam_boundaries, highlight_id=editing_bid or None)
            st.image(
                cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB),
                width=520,
                caption=f"Server-rendered normalized overlay across all {len(cam_boundaries)} saved boundaries ({src_note}).",
            )
        with ov2:
            st.dataframe(
                pd.DataFrame([
                    {
                        "ID": b["boundary_id"],
                        "Name": b["name"],
                        "Type": b["boundary_type"],
                        "Mode / Dir": b.get("direction_mode", "BOTH"),
                        "Dwell (s)": b.get("dwell_threshold_sec", 0.0),
                        "Classes": ", ".join(b.get("target_classes") or []),
                        "Linked Rule": b.get("rule_id") or "(none yet)",
                        "Active": "YES" if b.get("is_enabled", 1) else "NO",
                    }
                    for b in cam_boundaries
                ]),
                hide_index=True,
                width="stretch",
            )
            act1, act2, act3 = st.columns([2, 1, 1])
            mg_bid = act1.selectbox("Manage Saved Boundary", [b["boundary_id"] for b in cam_boundaries], key="mz_manage_bid")
            mg_bnd = bnd_map[mg_bid]
            mg_on = bool(mg_bnd.get("is_enabled", 1))
            if act2.button("Disable" if mg_on else "Enable", key="mz_toggle_bnd_btn", width="stretch"):
                set_protect_boundary_enabled(mg_bid, not mg_on)
                st.session_state["mz_loaded_token"] = ""
                st.session_state["protect_flash"] = ("success", f"Boundary {mg_bid} {'disabled' if mg_on else 'enabled'}.")
                st.rerun()
            if act3.button("Delete", key="mz_delete_bnd_btn", width="stretch"):
                # Disable any linked rules so they cannot continue firing on a deleted boundary
                for r in rules:
                    rp = _params(r)
                    if rp.get("boundary_id") == mg_bid and r.get("is_enabled", 1):
                        set_protect_rule_enabled(r["rule_id"], False)
                delete_protect_boundary(mg_bid)
                st.session_state["mz_loaded_token"] = ""
                st.session_state["protect_flash"] = ("warning", f"Deleted boundary {mg_bid} from {sel_cam}.")
                st.rerun()

        with st.expander("Attach & Approve Monitoring Rule for Saved Boundary", expanded=True):
            st.caption("Creates or updates a StructuredProtectRule linked to the saved boundary. Mandatory operator approval is required before activation.")
            link_bid = st.selectbox(
                "Select Saved Boundary to Monitor",
                [b["boundary_id"] for b in cam_boundaries],
                format_func=lambda bid: f"{bnd_map[bid]['name']} ({bnd_map[bid]['boundary_type']} · {bid})",
                key="mz_link_bnd_sel",
            )
            chosen_bnd = bnd_map[link_bid]
            rule_spec = build_rule_spec_from_boundary(chosen_bnd, source_mode="manual")
            st.markdown(
                f"- **Rule ID:** `{rule_spec['rule_id']}` | **Type:** `{rule_spec['rule_type']}` | "
                f"**Camera:** `{rule_spec['camera_id']}` | **Priority:** `{rule_spec['priority']}`"
            )
            st.json(rule_spec["parameters"], expanded=False)
            approve_bnd_rule = st.checkbox(
                "I confirm this boundary monitoring rule matches my intent and approve activating it.",
                value=False,
                key="mz_approve_rule_chk",
            )
            if st.button(
                "Approve & Activate Monitoring Rule",
                type="primary",
                key="mz_activate_bnd_rule_btn",
                disabled=not approve_bnd_rule,
            ):
                try:
                    saved_r = activate_structured_rule(
                        rule_spec,
                        operator_approved=True,
                        approved_by=C.operator_name(),
                        cameras=cams,
                        rules=rules,
                    )
                except ValueError as exc:
                    st.error(f"Rule activation failed: {exc}")
                else:
                    st.session_state["protect_flash"] = (
                        "success",
                        f"Activated rule {saved_r['rule_id']} for boundary '{chosen_bnd['name']}' on {sel_cam}.",
                    )
                    st.rerun()
    else:
        st.info(f"No visual monitoring boundaries saved on {sel_cam} yet. Draw on the preview above and click Save Boundary.")

    # Legacy embedded rule zones (read-only view for backward compatibility)
    zr = [r for r in rules if r.get("rule_type") == "ZONE_INTRUSION" or (_params(r).get("zone_coords"))]
    if zr:
        with st.expander("Legacy Rule-Embedded Zones (Read-Only)", expanded=False):
            rows = []
            for r in zr:
                p = _params(r)
                rows.append({
                    "Rule ID": r["rule_id"],
                    "Camera": r["camera_id"],
                    "Name": r["name"],
                    "Coordinates": _format_geom_text(p.get("zone_coords") or []) or "default",
                    "Classes": ", ".join(p.get("target_classes") or []) or "default",
                    "Dwell (s)": p.get("dwell_sec", 0),
                    "Enabled": "yes" if r.get("is_enabled", 1) else "no",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------- schedules
def _schedules(rules) -> None:
    st.subheader("Monitoring schedules")
    st.caption("Schedules are SCHEDULE_ENTRY rules: a detection of a listed class between the start and end hour "
               "raises a candidate. Hours use this computer's local clock at the time of the pass (not verified "
               "against any reference). Create one in Detection rules (type SCHEDULE_ENTRY).")
    sr = [r for r in rules if r.get("rule_type") == "SCHEDULE_ENTRY"]
    if not sr:
        st.info("No monitoring schedule configured yet.")
        return
    st.dataframe(pd.DataFrame([{
        "Rule ID": r["rule_id"], "Camera": r["camera_id"], "Name": r["name"],
        "Window": f"{int(_params(r).get('start_hour', 22)):02d}:00 - {int(_params(r).get('end_hour', 6)):02d}:00",
        "Zone": "Polygon" if _params(r).get("zone_coords") else "Full camera",
        "Classes": ", ".join(_params(r).get("target_classes") or []) or "default",
        "Dwell (s)": _params(r).get("dwell_sec", 0), "Enabled": "yes" if r.get("is_enabled", 1) else "no",
    } for r in sr]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- groups (JSON file, no schema change)
def _groups(cameras, settings) -> None:
    st.subheader("Camera groups")
    st.caption(f"Stored in `{C.settings_path().name}` in the PROTECT output folder (no database change). Groups "
               "filter the camera wall.")
    groups: Dict[str, List[str]] = dict(settings.get("camera_groups") or {})
    if groups:
        st.dataframe(pd.DataFrame([{"Group": g, "Cameras": ", ".join(c) or "(empty)"} for g, c in sorted(groups.items())]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No camera group yet.")
    with st.form("protect_cfg_group_form"):
        g1, g2 = st.columns([1, 2])
        gname = g1.text_input("Group name", key="cfg_group_name", placeholder="Perimeter…")
        gcams = g2.multiselect("Cameras in the group", [c["camera_id"] for c in cameras], key="cfg_group_cams")
        if st.form_submit_button("Save Group"):
            gname = gname.strip()
            if not gname:
                st.error("Not saved: enter a group name.")
            else:
                groups[gname] = list(gcams)
                settings["camera_groups"] = groups
                C.save_settings(settings)
                st.session_state["protect_flash"] = ("success", f"Camera group '{gname}' saved.")
                st.rerun()
    if groups:
        d1, d2 = st.columns([2, 1])
        gdel = d1.selectbox("Remove a group", sorted(groups), key="cfg_group_del")
        if d2.button("Remove Group", key="btn_cfg_group_del"):
            groups.pop(gdel, None)
            settings["camera_groups"] = groups
            C.save_settings(settings)
            st.rerun()


# ---------------------------------------------------------------- alert preferences (JSON file)
def _preferences(settings) -> None:
    st.subheader("Alert preferences")
    prefs = dict(settings.get("alert_preferences") or C.DEFAULT_PREFS)
    st.info("Delivery is local only: alerts are logged in this app (IN_APP for live, SIMULATION_SANDBOX for "
            "simulation) and are never sent. Email, SMS, webhook delivery and dispatch are not available (gated, C2). "
            "A person decides any escalation.")
    with st.form("protect_cfg_prefs_form"):
        p1, p2 = st.columns(2)
        chime = p1.checkbox("Play a short in-browser chime for unacknowledged live alerts in the banner",
                            value=bool(prefs["chime_enabled"]), key="chk_protect_sound",
                            help="Never for simulation-only alerts.")
        inc_sim = p1.checkbox("Include simulation alerts in MONITOR › Important alerts",
                              value=bool(prefs["important_include_simulation"]), key="cfg_pref_inc_sim")
        banner = p2.selectbox("Banner shows unacknowledged alerts at or above", C.PRIORITIES,
                              index=C.PRIORITIES.index(prefs["banner_min_priority"])
                              if prefs["banner_min_priority"] in C.PRIORITIES else 1, key="cfg_pref_banner")
        imp = p2.selectbox("Important alerts (MONITOR) at or above", C.PRIORITIES,
                           index=C.PRIORITIES.index(prefs["important_min_priority"])
                           if prefs["important_min_priority"] in C.PRIORITIES else 2, key="cfg_pref_important")
        if st.form_submit_button("Save Preferences"):
            settings["alert_preferences"] = {"chime_enabled": bool(chime), "banner_min_priority": banner,
                                             "important_min_priority": imp, "important_include_simulation": bool(inc_sim)}
            C.save_settings(settings)
            st.session_state["protect_flash"] = ("success", "Alert preferences saved.")
            st.rerun()
    if settings.get("updated_at"):
        st.caption(f"Last saved {settings['updated_at']} (this computer's clock).")
