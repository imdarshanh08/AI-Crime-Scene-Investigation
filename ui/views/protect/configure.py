"""PROTECT CONFIGURE: cameras, detection rules, restricted zones, monitoring schedules, camera groups and alert
preferences.

Cameras and rules use the existing `protect_cameras` and `protect_rules` tables. Camera groups and alert
preferences have no table; they are kept in a small JSON file (`common.settings_path()`, under the PROTECT
output folder), so no database schema change is needed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from services.protect.protect_engine import (
    RULE_TYPE_HELP,
    build_rule_params,
    mask_rtsp_credentials,
    unmask_with_stored,
)
from storage.db_manager import get_protect_alerts, get_protect_rules, save_protect_camera, save_protect_rule
from ui.views.protect import common as C


def render_configure(cameras: List[Dict[str, Any]], settings: Dict[str, Any]) -> None:
    st.caption("Settings for cameras, rules and alerts. Rules are applied by every pass (RECORDED replay and LIVE) "
               "on the camera they target.")
    t_cam, t_rules, t_zones, t_sched, t_groups, t_prefs = st.tabs([
        "Cameras", "Detection rules", "Restricted zones", "Monitoring schedules", "Camera groups", "Alert preferences"])
    rules = get_protect_rules()
    with t_cam:
        _cameras(cameras)
    with t_rules:
        _rules(rules, cameras)
    with t_zones:
        _zones(rules)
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


# ---------------------------------------------------------------- rules (existing editor, labels and keys kept)
def _rules(rules, cameras) -> None:
    st.subheader("Active Security Rules & Detection Boundaries")
    st.dataframe(pd.DataFrame([{
        "Rule ID": r["rule_id"], "Camera ID": r["camera_id"], "Rule Name": r["name"], "Type": r["rule_type"],
        "Priority": r["priority"], "Parameters": r["parameters_json"], "Active": "yes" if r.get("is_enabled", 1) else "no",
    } for r in rules]), width="stretch", hide_index=True)
    st.caption("Rules are heuristics on detector output. No rule has a measured precision or recall.")

    with st.expander("Configure New Security Rule", expanded=False):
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
                                             ["person", "car", "motorcycle", "bicycle", "truck", "backpack", "handbag",
                                              "suitcase"], default=["person"], key="rule_classes")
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
                    else:
                        parsed = build_rule_params(new_type, {
                            "zone_text": zone_text, "target_classes": target_classes, "dwell_sec": dwell,
                            "start_hour": start_h, "end_hour": end_h, "threshold": crowd,
                            "threshold_sec": unattended})
                except ValueError as exc:      # json.JSONDecodeError is a ValueError
                    what = "invalid parameters JSON" if (new_params or "").strip() else "invalid parameters"
                    st.error(f"Not saved: {what} ({exc}). A malformed stored rule would be skipped by every "
                             "pass on this camera, so it would never raise an alert.")
                else:
                    if not new_cam_id:
                        st.error("Not saved: there is no camera to attach the rule to. Add a camera first.")
                    else:
                        save_protect_rule(new_r_id, new_cam_id, new_name, new_type, json.dumps(parsed), new_prio)
                        st.success(f"Configured security rule {new_r_id}!")
                        st.rerun()


def _params(r) -> Dict[str, Any]:
    try:
        p = json.loads(r.get("parameters_json") or "{}")
        return p if isinstance(p, dict) else {}
    except ValueError:
        return {}


# ---------------------------------------------------------------- zones
def _zones(rules) -> None:
    st.subheader("Restricted zones")
    st.caption("Zones are the `zone_coords` of ZONE_INTRUSION rules, in pixels of the camera image. Create or change "
               "one in Detection rules (type ZONE_INTRUSION).")
    zr = [r for r in rules if r.get("rule_type") == "ZONE_INTRUSION"]
    if not zr:
        st.info("No restricted zone configured yet.")
        return
    rows = []
    for r in zr:
        p = _params(r)
        rows.append({"Rule ID": r["rule_id"], "Camera": r["camera_id"], "Name": r["name"],
                     "Zone points": "; ".join(f"{x},{y}" for x, y in (p.get("zone_coords") or []))
                     or "default (rule has no zone_coords)",
                     "Classes": ", ".join(p.get("target_classes") or []) or "default",
                     "Dwell (s)": p.get("dwell_sec", 0), "Enabled": "yes" if r.get("is_enabled", 1) else "no"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    pick = st.selectbox("Preview a zone on the camera's latest alert snapshot", [r["rule_id"] for r in zr],
                        key="cfg_zone_preview")
    r = next(x for x in zr if x["rule_id"] == pick)
    coords = _params(r).get("zone_coords") or []
    snap = C.latest_snapshot(r["camera_id"], get_protect_alerts(camera_id=r["camera_id"], exclude_test=True))
    if not coords:
        st.caption("This rule has no stored zone points.")
    elif not snap:
        st.caption(f"No stored snapshot for {r['camera_id']} to draw the zone on yet.")
    else:
        import cv2
        import numpy as np

        img = cv2.imread(str(snap["snapshot_path"]))
        if img is None:
            st.caption("The latest snapshot could not be read.")
            return
        pts = np.array(coords, np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts], True, (0, 200, 255), 2)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width=560,
                 caption="Zone drawn on a display copy of the latest alert snapshot (the stored file is unchanged). "
                         "It is meaningful only if the camera resolution matches the zone's pixel coordinates.")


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
        "Window": f"{_params(r).get('start_hour', 22):02d}:00 - {_params(r).get('end_hour', 6):02d}:00",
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
