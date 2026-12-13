"""PROTECT INTELLIGENCE: Visual, Audio, and Network & Graph, limited to what the current mode supports.

Audio exists only for recorded/simulation footage (acoustic impulses measured in the replay's audio track);
live audio is not implemented. The graph is PROTECT's own small graph, separate from the case evidence graph.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from services.protect.protect_engine import build_protect_evidence_graph
from services.protect.threat_engine import correlate_security_incidents
from storage.db_manager import get_protect_alerts, get_protect_incidents, save_protect_incident
from ui.views.protect import common as C


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def render_intelligence(mode: str) -> None:
    recorded = C.is_recorded(mode)
    st.caption(f"Showing what {'RECORDED (simulation sandbox)' if recorded else 'LIVE'} mode supports. "
               "Switch the mode at the top to see the other.")
    t_vis, t_aud, t_net = st.tabs(["Visual", "Audio", "Network & Graph"])
    with t_vis:
        _visual(recorded)
    with t_aud:
        render_audio(recorded)
    with t_net:
        _graph(recorded)
        st.divider()
        _correlations()


# ---------------------------------------------------------------- visual
def _visual(recorded: bool) -> None:
    st.subheader("Visual intelligence")
    with st.container(border=True):
        st.markdown("**What the detector can and cannot see**")
        st.markdown(
            f"- Objects: COCO-80 classes from {_detector_label()} (for example person, car, motorcycle, bus, truck, bicycle, "
            "backpack, handbag, suitcase), tracked across sampled frames with ByteTrack.\n"
            "- Weapon-like objects: only the COCO class names knife, scissors and baseball bat. The standard weights "
            "have no firearm class and no weapon model is installed, so firearm detection is not available.\n"
            "- Behaviour: none is recognised. \"Possible confrontation\" is a pixel-proximity rule; crowd, unattended "
            "object and tampering are heuristics.\n"
            "- No rule has a measured precision or recall (no labelled data).")
    alerts = [a for a in get_protect_alerts(is_simulation=recorded, exclude_test=True) if a.get("rule_id") != "SYS-CONN"]
    scope = "simulation sandbox" if recorded else "live"
    if not alerts:
        st.info(f"No {scope} rule detection recorded yet. "
                + ("Replay footage in MONITOR to produce some." if recorded else "Run a pass on a live camera in MONITOR."))
        return
    frame = pd.DataFrame([{"Camera": a["camera_id"], "Type": C.alert_kind(a)[0]} for a in alerts])
    st.markdown(f"**{scope.capitalize()} rule detections by camera and type**")
    st.dataframe(pd.crosstab(frame["Camera"], frame["Type"]), width="stretch")
    st.caption(f"{len(alerts)} stored rule candidate(s). Counts of candidates, not of confirmed events.")


# ---------------------------------------------------------------- audio
def render_audio(recorded: bool = True) -> None:
    """Acoustic impulse alerts from recorded or simulated audio tracks; live audio is not implemented."""
    st.subheader("Audio Intelligence: acoustic events")
    st.info("Live audio not implemented: PROTECT does not read audio from RTSP streams or camera microphones. Also not "
            "implemented in PROTECT: speech intelligence, anonymous speaker diarization and a trained sound-event "
            "model (PANNs runs in INVESTIGATE only).")
    if not recorded:
        st.caption("Switch to RECORDED to review acoustic impulses measured in replayed footage.")
        return
    st.caption("Acoustic alerts are raised only for a measured impulse (fast rise, high peak-to-mean ratio) in the audio "
               "track of a replayed clip (Progressive Run). The label is a rule-based candidate with no model "
               "confidence; it is not a confirmed gunshot, scream or breakage.")
    acoustic = [a for a in get_protect_alerts(exclude_test=True) if str(a.get("category") or "") == "ACOUSTIC_IMPULSE"
                or "ACOUSTIC" in str(a.get("rule_id") or "").upper()]
    if not acoustic:
        st.caption("No acoustic alerts recorded. Run a Progressive Run on a clip with an audio track to analyse it.")
        return
    st.dataframe(pd.DataFrame([{
        "Alert": a.get("alert_id"), "Camera": a.get("camera_id"), "Time in clip (s)": a.get("timestamp_sec"),
        "Title": a.get("title"), "Risk score (heuristic)": a.get("incident_risk_score"), "Status": a.get("status"),
    } for a in acoustic]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- network & graph
def _graph(recorded: bool) -> None:
    st.subheader("PROTECT incident graph")
    st.caption("Cameras, rules, alerts and correlated incidents in PROTECT's own graph, kept apart from INVESTIGATE "
               "and FIND. A link means a record refers to another, not that events are connected.")
    options = ["🧪 Simulation Sandbox Only", "🔴 Live Feeds Only", "🌐 All Scope (Cameras, Rules, Alerts & Incidents)"]
    if not recorded:
        options = [options[1], options[0], options[2]]
    label = st.selectbox("Graph Scope Isolation", options, key="protect_graph_scope")
    scope = "LIVE" if "Live" in label else ("SIMULATION" if "Simulation" in label else "ALL")
    G = build_protect_evidence_graph(scope=scope)
    count = {t: sum(1 for _, d in G.nodes(data=True) if d.get("type") == t) for t in ("CAMERA", "RULE", "ALERT", "INCIDENT")}
    c = st.columns(5)
    c[0].metric("Nodes", G.number_of_nodes())
    c[1].metric("Cameras", count["CAMERA"])
    c[2].metric("Rules", count["RULE"])
    c[3].metric("Alerts", count["ALERT"])
    c[4].metric("Correlated incidents", count["INCIDENT"])
    if G.number_of_nodes() == 0:
        st.info("The graph is empty for this scope.")
        return
    with st.expander("Inspect graph nodes and edges", expanded=False):
        tabs = st.tabs(["Incidents", "Alerts", "Rules", "Cameras", "Edges"])
        for tab, t in zip(tabs[:3], ("INCIDENT", "ALERT", "RULE")):
            with tab:
                items = [d.get("label", n) for n, d in G.nodes(data=True) if d.get("type") == t]
                st.code("\n".join(items), language="text") if items else st.caption("None in this scope.")
        with tabs[3]:
            st.code("\n".join(f"{n}: {d.get('label', '')} [{d.get('health_status', '')}]"
                              for n, d in G.nodes(data=True) if d.get("type") == "CAMERA") or "none", language="text")
        with tabs[4]:
            st.code("\n".join(f"{u} -[{G.edges[u, v].get('relation', '')}]-> {v}" for u, v in G.edges()) or "none",
                    language="text")


def _correlations() -> None:
    st.subheader("Correlated incidents")
    st.caption("Alerts on different cameras within a time window are grouped. This is temporal co-occurrence on the "
               "pass clock, not evidence that they are one incident or that anyone moved between cameras.")
    if st.button("Scan & Correlate Alerts", key="btn_run_correlation"):
        new = correlate_security_incidents(get_protect_alerts(exclude_test=True), transit_window_sec=600.0)
        for inc in new:
            save_protect_incident(incident_id=inc["incident_id"], title=inc["title"],
                                  primary_camera_id=inc["primary_camera_id"], severity=inc["severity"],
                                  incident_risk_score=inc["incident_risk_score"], summary=inc["summary"],
                                  participating_cameras=inc["participating_cameras"],
                                  related_alert_ids=inc["related_alert_ids"])
        st.session_state["protect_flash"] = ("success", f"Correlation scan complete: {len(new)} group(s) saved.")
        st.rerun()
    incidents = get_protect_incidents(exclude_test=True)
    if not incidents:
        st.info("No correlated group yet. Groups need alerts on more than one camera; run a scan above.")
        return
    for inc in incidents:
        sev = str(inc.get("severity", "")).upper()
        risk = float(inc.get("incident_risk_score", 0.0) or 0.0)
        with st.expander(f"[{sev}] {inc['title']} (heuristic risk {risk:.1f}/100) — {inc['status']}", expanded=False):
            st.markdown(f"**Group ID**: `{inc['incident_id']}`  \n**Summary**: {inc['summary']}  \n"
                        f"**Cameras**: `{', '.join(inc.get('participating_cameras', []))}`  \n"
                        f"**Alerts in group**: {len(inc.get('related_alert_ids', []))}")
            st.caption(f"Created {inc.get('created_at', '')} (app clock).")
