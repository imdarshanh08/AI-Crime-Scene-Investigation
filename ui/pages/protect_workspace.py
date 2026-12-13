"""TRACE-AI: PROTECT command centre — live and recorded CCTV monitoring with reviewable alerts.

One mode selector (RECORDED: testing and simulation on recorded footage; LIVE: RTSP/IP cameras in bounded passes)
and four areas, rendered by `ui/views/protect/`:

- MONITOR (default): camera wall, important alerts, recent passes, RECORDED replay or LIVE camera control;
- CONFIGURE: cameras, detection rules, restricted zones, monitoring schedules, camera groups, alert preferences;
- ALERTS & RESPONSE: review, acknowledge, escalate, notes, import into a case, incident history, local log;
- INTELLIGENCE: Visual, Audio (recorded/simulation only), Network & Graph.

Notifications are local records only (LOGGED_LOCAL / SIMULATION_SANDBOX); nothing is delivered outside the app.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from services.protect.protect_engine import get_live_monitor_registry
from storage.db_manager import get_protect_alerts, get_protect_cameras, get_protect_notifications
from ui.theme import inject_theme, render_hero_header, render_html
from ui.views.protect import common as C
from ui.views.protect.alerts import render_alerts
from ui.views.protect.configure import render_configure
from ui.views.protect.intelligence import render_intelligence
from ui.views.protect.monitor import render_monitor, run_pending_live_pass

AREAS = ["MONITOR", "CONFIGURE", "ALERTS & RESPONSE", "INTELLIGENCE"]


def _render_opened_alert() -> None:
    """An alert opened from the Evidence Graph: its stored record with original times and provenance."""
    alert_id = st.session_state.get("protect_open_alert")
    if not alert_id:
        return
    a = next((x for x in get_protect_alerts() if x.get("alert_id") == alert_id), None)
    with st.container(border=True):
        if a is None:
            st.warning(f"Alert {alert_id} is no longer stored.")
        else:
            st.markdown(f"**{escape(str(a.get('title') or ''))}** · `{alert_id}` · priority {a.get('priority')} · "
                        f"status {a.get('status')}")
            st.caption("A rule-based candidate, not a confirmed incident. Times as stored: the monitoring pass "
                       f"clock {a.get('timestamp_str')} and {a.get('timestamp_sec')} s into the sampled stream chunk "
                       "(not a verified event time).")
            st.json({k: a.get(k) for k in ("camera_id", "rule_id", "category", "incident_risk_score",
                                           "investigation_id", "incident_id", "snapshot_path", "clip_path",
                                           "created_at")}, expanded=False)
            snap = a.get("snapshot_path")
            if snap and Path(snap).is_file():
                st.image(snap, caption="Stored alert snapshot (annotated copy)", width=480)
            st.caption("Acknowledge, escalate or add notes in ALERTS & RESPONSE.")
        if st.button("Close this alert record", key="protect_close_opened_alert"):
            st.session_state.pop("protect_open_alert", None)
            st.rerun()


def _render_notifications_log() -> None:
    """Local notification records. Nothing is delivered outside the app (C2): IN_APP rows are LOGGED_LOCAL and
    simulation rows SIMULATION_SANDBOX / SIMULATED."""
    notifs = get_protect_notifications()
    n1, n2, n3 = st.columns(3)
    n1.metric("Total Logged Notifications", len(notifs))
    n2.metric("In-App Logged Locally", sum(1 for n in notifs if n.get("channel") == "IN_APP"))
    n3.metric("Simulation Sandbox Logged", sum(1 for n in notifs if n.get("channel") == "SIMULATION_SANDBOX"))
    st.caption("These are records in this app. No email, SMS, webhook or dispatch exists; a person decides any "
               "escalation.")
    if not notifs:
        st.info("No local notifications logged yet.")
        return
    ch = st.selectbox("Filter Notification Channel", ["ALL", "IN_APP", "SIMULATION_SANDBOX"], key="notif_ch_filter")
    rows = []
    for n in notifs:
        if ch != "ALL" and n.get("channel") != ch:
            continue
        try:
            payload = json.loads(n.get("payload_json") or "{}")
        except ValueError:
            payload = {}
        status = str(n.get("delivery_status") or "")
        if status == "DELIVERED":      # legacy value written by the alert table's default; nothing was ever sent
            status = "LOGGED_LOCAL (stored as 'DELIVERED'; nothing was sent)"
        rows.append({
            "Notification ID": n["notification_id"], "Alert": n["alert_id"],
            "Title": payload.get("title", n.get("alert_id")), "Priority": payload.get("priority", "-"),
            "Channel": n["channel"], "Recipient (local role)": n["recipient"], "Record status": status,
            "Logged at": n["sent_at"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_banner(prefs) -> None:
    """Unacknowledged alerts at or above the preferred priority. Simulation-only alerts never chime."""
    pending = [a for a in get_protect_alerts(exclude_test=True)
               if C.at_least(a.get("priority"), prefs.get("banner_min_priority", "HIGH"))
               and a.get("rule_id") != "SYS-CONN"
               and str(a.get("status") or "").upper() not in ("RESOLVED", "FALSE_POSITIVE")
               and not a.get("acknowledged_at")]
    if not pending:
        return
    only_sim = all(C.is_sim_alert(a) for a in pending)
    title = ("SIMULATION ALERTS AWAITING ACKNOWLEDGEMENT — SANDBOX, NOT A LIVE INCIDENT" if only_sim
             else "ALERTS AWAITING ACKNOWLEDGEMENT — CANDIDATES FOR HUMAN REVIEW")
    latest = pending[0]
    counts = " · ".join(f"{sum(1 for a in pending if str(a.get('priority')).upper() == p)} {p}"
                        for p in C.PRIORITIES if any(str(a.get("priority")).upper() == p for a in pending))
    chime = "" if (only_sim or not prefs.get("chime_enabled", True)) else """
        <script>(function(){try{const A=window.AudioContext||window.webkitAudioContext;if(!A)return;const c=new A();
        const n=c.currentTime,o=c.createOscillator(),g=c.createGain();o.type='sine';o.frequency.setValueAtTime(880,n);
        o.frequency.setValueAtTime(587,n+0.15);g.gain.setValueAtTime(0.18,n);g.gain.exponentialRampToValueAtTime(0.001,n+0.45);
        o.connect(g);g.connect(c.destination);o.start(n);o.stop(n+0.48);}catch(e){}})();</script>"""
    border = "#38bdf8" if only_sim else "#ef4444"
    render_html(f"""
        <div role="status" aria-live="polite" style="border: 1px solid {border}; border-radius: 8px; padding: 10px 16px; margin-bottom: 12px; background: rgba(15, 23, 42, 0.8);">
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 800; color: {border};">{escape(title)}</div>
            <div style="color: #cbd5e1; font-size: 0.82rem; margin-top: 2px;">
                {len(pending)} unacknowledged ({escape(counts)}). Latest: {escape(str(latest.get('title')))}
                ({escape(str(latest.get('camera_id')))}, pass clock {escape(str(latest.get('timestamp_str')))}).
                Review in ALERTS &amp; RESPONSE.
            </div>
            {chime}
        </div>
    """)


def render() -> None:
    inject_theme()
    top1, top2 = st.columns([4, 1])
    with top1:
        render_hero_header("PROTECT — CCTV MONITORING COMMAND CENTRE",
                           "LIVE RTSP CAMERAS • RECORDED REPLAY • RULE CANDIDATES FOR HUMAN REVIEW • LOCAL-ONLY ALERTS",
                           badge_text="PROTECT")
    with top2:
        st.write("")
        if st.button("Platform Hub", width="stretch", key="btn_protect_hub"):
            st.session_state["active_workspace"] = "LANDING"
            st.switch_page("ui/pages/landing.py")

    mode = st.radio(
        C.MODE_LABEL, C.MODE_OPTIONS, index=0, horizontal=True, key="protect_mode",
        help="RECORDED replays case CCTV or simulation footage with the same detection, rules and alerts, in the "
             "simulation sandbox (never delivered). LIVE samples RTSP/IP cameras in bounded passes. RTSP connections "
             "exist only in PROTECT; physical-camera operation has not been validated.",
    )
    if C.is_recorded(mode):
        st.caption("RECORDED · simulation sandbox: alerts are tagged [SIMULATION] and logged to the sandbox channel.")
    else:
        st.caption("LIVE · RTSP / IP cameras in bounded passes while this page is open. Not validated on physical "
                   "cameras (no hardware test executed).")

    settings = C.load_settings()
    banner_slot = st.empty()
    with banner_slot.container():
        _render_banner(settings["alert_preferences"])
    flash_slot = st.empty()
    flash = st.session_state.pop("protect_flash", None)
    if flash:
        with flash_slot.container():
            getattr(st, flash[0], st.info)(flash[1])
    opened_slot = st.empty()
    with opened_slot.container():
        _render_opened_alert()

    cameras = get_protect_cameras()
    registry_summary = get_live_monitor_registry().summary()
    t_mon, t_cfg, t_alerts, t_intel = st.tabs(AREAS, default="MONITOR", key="protect_workspace_area_tab")
    with t_mon:
        render_monitor(mode, cameras, registry_summary, settings)
    with t_cfg:
        render_configure(cameras, settings)
    with t_alerts:
        render_alerts(_render_notifications_log)
    with t_intel:
        render_intelligence(mode)

    run_pending_live_pass()          # one bounded pass of an active LIVE monitoring run, then a rerun


if __name__ == "__main__":
    render()
