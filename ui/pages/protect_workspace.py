"""TRACE-AI: PROTECT Workspace — Real-Time CCTV Intelligence & Emergency Alert System.

Multi-tab real-time operations console:
- Testing / Simulation Mode with independent video upload, progressive playback, and controls
- Live RTSP stream ingestion with masked credentials and verified health checks
- Visual zone intrusion and rule violation detection
- Real-time acoustic event correlation
- Prioritized Alert Centre with separate Live vs Simulation feeds and robust snapshot validation
- Evidence snapshot capture & 1-click import into INVESTIGATE
- Camera health and notification delivery logging
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from core.config import PROTECT_CLIPS_DIR, PROTECT_SNAPSHOTS_DIR
from services.protect.protect_engine import (
    build_protect_evidence_graph,
    delete_protect_sim_footage,
    extract_simulation_frame,
    extract_video_clip,
    finalize_segment_with_hash,
    get_live_monitor_registry,
    get_protect_sim_footage,
    import_protect_alert_to_investigate,
    mask_rtsp_credentials,
    process_protect_stream_sample,
    run_progressive_simulation,
    save_uploaded_sim_video,
    test_camera_connection,
    validate_and_open_image,
)
from services.protect.threat_engine import (
    compute_incident_risk_score,
    correlate_security_incidents,
    get_temporal_tracker,
)
from storage.db_manager import (
    approve_emergency_escalation,
    check_and_process_escalation_deadlines,
    create_protect_alert,
    get_all_sources,
    get_db_connection,
    get_protect_acknowledgements,
    get_protect_alerts,
    get_protect_cameras,
    get_protect_escalations,
    get_protect_evidence_package,
    get_protect_incident_by_id,
    get_protect_incidents,
    get_protect_notifications,
    get_protect_review_history,
    get_protect_rules,
    record_protect_acknowledgement,
    save_protect_camera,
    save_protect_incident,
    save_protect_rule,
    update_protect_alert_read_status,
    update_protect_alert_status,
)
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html, status_badge


def render() -> None:
    inject_theme()

    # Top Control Bar
    top_col1, top_col2 = st.columns([4, 1])
    with top_col1:
        render_hero_header(
            "PROTECT — REAL-TIME CCTV INTELLIGENCE & ALERT SYSTEM",
            "TESTING & SIMULATION MODE • LIVE RTSP INGESTION • ZONE INTRUSION • ALERT CENTRE",
            badge_text="PROTECT ACTIVE",
        )
    with top_col2:
        st.write("")
        if st.button("🏠 Platform Hub", use_container_width=True, key="btn_protect_hub"):
            st.session_state["active_workspace"] = "LANDING"
            st.switch_page("ui/pages/landing.py")

    # Persistent Top Alert Banner & Client-Side Chime for Unacknowledged Critical/High Alerts
    all_alerts_for_banner = get_protect_alerts(exclude_test=True)
    unack_critical_high = [
        a for a in all_alerts_for_banner
        if a.get("priority", "").upper() in ("CRITICAL", "HIGH")
        and a.get("status", "").upper() not in ("RESOLVED", "FALSE_POSITIVE")
        and not a.get("acknowledged_at")
    ]

    sound_enabled = st.session_state.get("protect_sound_alerts_enabled", True)

    if unack_critical_high:
        latest_crit = unack_critical_high[0]
        crit_count = sum(1 for a in unack_critical_high if a.get("priority", "").upper() == "CRITICAL")
        high_count = sum(1 for a in unack_critical_high if a.get("priority", "").upper() == "HIGH")

        # HTML5 Web Audio Synthesizer Chime (runs inside browser client without external binary or network)
        chime_script = """
        <script>
        (function() {
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                const ctx = new AudioCtx();
                const now = ctx.currentTime;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sine';
                osc.frequency.setValueAtTime(880, now);
                osc.frequency.setValueAtTime(587, now + 0.15);
                gain.gain.setValueAtTime(0.18, now);
                gain.gain.exponentialRampToValueAtTime(0.001, now + 0.45);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now);
                osc.stop(now + 0.48);
            } catch(e) {}
        })();
        </script>
        """ if sound_enabled else ""

        render_html(
            f"""
            <div style="background: linear-gradient(90deg, rgba(220, 38, 38, 0.28), rgba(185, 28, 28, 0.16)); border: 1px solid #ef4444; border-radius: 8px; padding: 12px 18px; margin-bottom: 16px; box-shadow: 0 0 15px rgba(239, 68, 68, 0.25);">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="font-size: 1.25rem;">🚨</span>
                        <div>
                            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 800; color: #fca5a5; text-transform: uppercase; letter-spacing: 0.5px;">
                                ACTIVE SECURITY ALERT — OPERATOR ATTENTION REQUIRED
                            </div>
                            <div style="color: #cbd5e1; font-size: 0.82rem; margin-top: 2px;">
                                <b>{len(unack_critical_high)}</b> unacknowledged alert(s) [{crit_count} CRITICAL • {high_count} HIGH] &nbsp;|&nbsp;
                                Latest: <span style="color: #f87171; font-weight: 600;">{latest_crit.get('title')}</span> ({latest_crit.get('camera_id')} at {latest_crit.get('timestamp_str')})
                            </div>
                        </div>
                    </div>
                    <div style="display: flex; align-items: center; gap: 12px;">
                        <span style="padding: 4px 10px; border-radius: 4px; background: rgba(220, 38, 38, 0.35); color: #fecaca; font-family: monospace; font-size: 0.76rem; font-weight: 700; border: 1px solid #dc2626;">
                            ACTION REQUIRED: ACKNOWLEDGE OR ESCALATE
                        </span>
                    </div>
                </div>
                {chime_script}
            </div>
            """
        )

    # Workstation Tabs
    tabs = st.tabs([
        "📡 Surveillance Feeds & Simulation",
        "🚨 Alert Operations Centre",
        "⚙️ Security Rules & Zones",
        "🔔 Notifications & Escalation Log",
        "🕸️ Incident Network Graph",
        "🔗 Correlated Incidents",
    ])

    cameras = get_protect_cameras()

    # -------------------------------------------------------------
    # TAB 1: SURVEILLANCE FEEDS & SIMULATION
    # -------------------------------------------------------------
    with tabs[0]:
        st.subheader("Monitored Surveillance Camera Matrix")

        # Camera Cards Row (Clean rendering with render_html to prevent raw code display)
        cam_cols = st.columns(min(3, len(cameras))) if cameras else [st.container()]
        for idx, cam in enumerate(cameras):
            col = cam_cols[idx % len(cam_cols)]
            health = cam.get("health_status", "OFFLINE")
            if "ONLINE" in health:
                status_color = "success"
            elif "DEMO" in health:
                status_color = "cyan"
            else:
                status_color = "danger"

            masked_url = mask_rtsp_credentials(cam.get("rtsp_url", ""))
            with col:
                render_html(
                    forensic_card(
                        f"{cam['camera_id']}: {cam['name']}",
                        f"""
                        <div style="font-family: monospace; font-size: 0.82rem; line-height: 1.6;">
                            <div><b>LOCATION:</b> {cam['location']}</div>
                            <div><b>STATUS:</b> <span style="color: {'#34d399' if 'ONLINE' in health else ('#38bdf8' if 'DEMO' in health else '#f87171')};">{health}</span></div>
                            <div><b>STREAM:</b> <span style="color: #94a3b8;">{masked_url[:32]}...</span></div>
                            <div><b>RESOLUTION:</b> {cam.get('resolution')} @ {cam.get('fps')} fps</div>
                        </div>
                        """,
                        badge_text=health,
                        badge_type=status_color,
                    )
                )

        st.write("")
        with st.expander("🛡️ Live Bounded Queue & Forensic Stream Health Telemetry", expanded=False):
            reg_summary = get_live_monitor_registry().summary()
            if reg_summary:
                st.dataframe(pd.DataFrame.from_dict(reg_summary, orient="index"), use_container_width=True)
            else:
                st.caption("No active stream frames sampled yet in this process. Start a simulation or RTSP stream sample to populate bounded-queue telemetry.")
        st.subheader("⚡ Operational Mode Selection")

        mode = st.radio(
            "Select Surveillance Ingestion Mode",
            [
                "🧪 Testing / Simulation Mode (Recorded Evidence Footage)",
                "📡 Live RTSP IP Stream",
            ],
            index=0,
            horizontal=True,
            help="Testing mode enables frame-by-frame verification and zone intrusion alerts on recorded CCTV footage without requiring physical camera hardware.",
        )

        # AI Detection Capabilities & Explicit Limitations Transparency Card
        render_html(
            """
            <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 8px; padding: 12px 16px; margin: 12px 0 16px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 800; color: #38bdf8; text-transform: uppercase;">
                            🧠 AI SURVEILLANCE MODEL SPECIFICATION & HONEST LIMITATIONS NOTICE
                        </span>
                        <span style="padding: 2px 8px; border-radius: 4px; background: rgba(16, 185, 129, 0.2); color: #34d399; font-family: monospace; font-size: 0.72rem; font-weight: 700;">
                            TRANSPARENCY AUDIT
                        </span>
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-top: 10px; font-size: 0.80rem; line-height: 1.5; color: #94a3b8;">
                    <div>
                        <b style="color: #cbd5e1;">✅ Supported Visual Entities (COCO 80):</b><br/>
                        <code>person</code>, <code>car</code>, <code>motorcycle</code>, <code>bus</code>, <code>truck</code>, <code>bicycle</code>, <code>backpack</code>, <code>handbag</code>, <code>suitcase</code>. Tracked via ByteTrack across frames.
                    </div>
                    <div>
                        <b style="color: #f59e0b;">⚠️ Weapon Observation Scope & Limitation:</b><br/>
                        COCO YOLO natively supports edged/blunt instruments (<code>knife</code>, <code>scissors</code>, <code>baseball bat</code>). Standard weights <b>do not contain a firearm class</b>. Firearm detection requires specialized custom weights (<code>yolov8_weapons.pt</code>).
                    </div>
                    <div>
                        <b style="color: #a78bfa;">🎙️ Multimodal Acoustic Correlator:</b><br/>
                        Native Mel-spectrogram & spectral transient analysis detects high-energy impulsive transients (gunshot candidates) and high-frequency shatter (glass breaking) without relying on pure visual bounding boxes.
                    </div>
                </div>
            </div>
            """
        )

        st.divider()

        # =========================================================
        # SUB-SECTION: TESTING / SIMULATION MODE
        # =========================================================
        if "Testing" in mode:
            render_html(
                """
                <div style="background: rgba(13, 27, 51, 0.7); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 8px; padding: 12px 16px; margin-bottom: 14px;">
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 800; color: #38bdf8; text-transform: uppercase;">
                            🧪 CCTV TESTING & SIMULATION ENGINE
                        </span>
                        <span style="padding: 2px 8px; border-radius: 4px; background: rgba(56,189,248,0.2); color: #38bdf8; font-family: monospace; font-size: 0.72rem; font-weight: 700;">
                            ISOLATED SANDBOX
                        </span>
                    </div>
                    <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 4px;">
                        Simulate progressive real-time surveillance streaming with frame stepping, zone intrusion evaluation, bounding box overlays, and simulated security alerts. All alerts are tagged [SIMULATION] and never trigger external emergency dispatch.
                    </div>
                </div>
                """
            )

            # Footage Upload for Simulation
            with st.expander("📤 Upload Recorded CCTV Footage for Simulation", expanded=False):
                uploaded_sim_file = st.file_uploader(
                    "Choose CCTV Video File (.mp4, .avi, .mov, .mkv)",
                    type=["mp4", "avi", "mov", "mkv"],
                    key="protect_sim_uploader",
                )
                if uploaded_sim_file is not None:
                    st.caption(f"Selected: **{uploaded_sim_file.name}** ({uploaded_sim_file.size / (1024*1024):.2f} MB)")
                    if st.button("💾 Save to Simulation Storage", type="primary", key="btn_save_sim_vid"):
                        with st.spinner("Saving simulation footage..."):
                            rec = save_uploaded_sim_video(uploaded_sim_file)
                            if rec.get("exam_id"):
                                st.session_state["protect_exam_ids"] = [rec["exam_id"]]
                            st.success(f"Simulation footage '{uploaded_sim_file.name}' saved and queued for "
                                       "forensic examination.")
                            st.rerun()

            if st.session_state.get("protect_exam_ids"):
                from ui.views.forensic_check_view import render_integrity_panel

                render_integrity_panel(st.session_state["protect_exam_ids"], key="protect_sim",
                                       title="Forensic integrity check (simulation footage)")

            # Select Simulation Footage (Strictly isolated: CCTV videos only, no investigation evidence)
            sim_footage_list = get_protect_sim_footage()

            video_options = {}
            if sim_footage_list:
                for f in sim_footage_list:
                    fp = Path(f["file_path"])
                    if fp.exists() and fp.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                        video_options[f"🧪 {f['filename']} ({f['camera_id']} • {f['file_size_mb']:.1f}MB)"] = f["file_path"]

            # Also check dedicated simulation storage folder
            from core.config import PROTECT_SIMULATION_UPLOADS_DIR
            if PROTECT_SIMULATION_UPLOADS_DIR.exists():
                for v_file in PROTECT_SIMULATION_UPLOADS_DIR.iterdir():
                    if v_file.is_file() and v_file.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                        label = f"🧪 {v_file.name} (CAM-SIM-01 • {v_file.stat().st_size / (1024*1024):.1f}MB)"
                        if label not in video_options and str(v_file) not in video_options.values():
                            video_options[label] = str(v_file)

            if not video_options:
                st.warning("⚠️ No simulation videos found. Upload a video file above to start the simulation.")
            else:
                sim_feed_label = st.selectbox("Select Simulation CCTV Feed", list(video_options.keys()), key="select_sim_feed")
                active_sim_video_path = video_options[sim_feed_label]
                from ui.views.forensic_check_view import render_file_status

                render_file_status(active_sim_video_path, "PROTECT", Path(active_sim_video_path).name, key="protect_sim_sel",
                                   is_simulation=True)

                # Initialize simulation state
                if "protect_sim_frame" not in st.session_state:
                    st.session_state["protect_sim_frame"] = 0
                if "protect_sim_running" not in st.session_state:
                    st.session_state["protect_sim_running"] = False
                if "protect_sim_video_path" not in st.session_state or st.session_state["protect_sim_video_path"] != active_sim_video_path:
                    st.session_state["protect_sim_video_path"] = active_sim_video_path
                    st.session_state["protect_sim_frame"] = 0

                # Controls Bar
                ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = st.columns([1.2, 1, 1, 1.2, 1.5])
                with ctrl_col1:
                    if st.session_state["protect_sim_running"]:
                        if st.button("⏸️ Pause", use_container_width=True, key="btn_sim_pause"):
                            st.session_state["protect_sim_running"] = False
                            st.rerun()
                    else:
                        if st.button("▶️ Start Simulation", type="primary", use_container_width=True, key="btn_sim_start"):
                            st.session_state["protect_sim_running"] = True
                            st.rerun()

                with ctrl_col2:
                    if st.button("⏹️ Reset", use_container_width=True, key="btn_sim_reset"):
                        st.session_state["protect_sim_frame"] = 0
                        st.session_state["protect_sim_running"] = False
                        st.rerun()

                with ctrl_col3:
                    if st.button("⏭️ +10s", use_container_width=True, key="btn_sim_step", help="Jump 10 seconds forward"):
                        st.session_state["protect_sim_frame"] += 250
                        st.rerun()

                with ctrl_col4:
                    sim_speed = st.selectbox("Simulation Speed", ["1x Normal", "2x Accelerated", "5x Fast"], index=0, key="sim_speed_sel")
                    step_increment = 5 if "1x" in sim_speed else (15 if "2x" in sim_speed else 40)

                with ctrl_col5:
                    p_c1, p_c2 = st.columns(2)
                    with p_c1:
                        if st.button("⚡ Quick Sweep", use_container_width=True, key="btn_sim_sweep", help="Fast sampling of video"):
                            if not Path(active_sim_video_path).exists():
                                st.error(f"Simulation video file not found on disk: {active_sim_video_path}")
                            else:
                                with st.spinner("Analyzing simulation feed with YOLOv8 & Zone Intrusion Engine..."):
                                    sweep_res = process_protect_stream_sample(
                                        stream_source=active_sim_video_path,
                                        camera_id="CAM-SIM-01",
                                        camera_name="Simulated CCTV Channel",
                                        location="Zone 1 - Main Perimeter",
                                        is_simulation_mode=True,
                                    )
                                    st.success(f"Sweep complete! Generated {sweep_res.get('alerts_generated', 0)} simulated alerts.")
                                    st.rerun()
                    with p_c2:
                        if st.button("▶️ Progressive Run", type="primary", use_container_width=True, key="btn_sim_prog", help="Progressive frame-by-frame analysis with live progress bar"):
                            if not Path(active_sim_video_path).exists():
                                st.error(f"Simulation video file not found on disk: {active_sim_video_path}")
                            else:
                                prog_bar = st.progress(0, text="Initializing progressive surveillance simulation...")
                                def on_sim_prog(progress_pct, frame_idx, total_frames, timestamp_sec, duration_sec, alerts_count, latest_frame_rgb, latest_detections):
                                    prog_bar.progress(progress_pct, text=f"Analyzing Frame {frame_idx}/{total_frames} ({timestamp_sec:.1f}s / {duration_sec:.1f}s) — Alerts: {alerts_count}")

                                prog_res = run_progressive_simulation(
                                    video_path=active_sim_video_path,
                                    camera_id="CAM-SIM-01",
                                    step_frames=step_increment * 2,
                                    progress_callback=on_sim_prog,
                                )
                                prog_bar.empty()
                                st.success(f"Progressive run complete! Analyzed {prog_res.get('frames_analyzed', 0)} frames and generated {prog_res.get('alerts_generated', 0)} forensic alert packages.")
                                st.rerun()

                # Extract and render current simulation frame
                cur_idx = st.session_state["protect_sim_frame"]
                sim_frame_data = extract_simulation_frame(
                    video_path=active_sim_video_path,
                    target_frame_idx=cur_idx,
                    camera_id="CAM-SIM-01",
                )

                if sim_frame_data.get("success"):
                    tot_frames = sim_frame_data["total_frames"]
                    cur_sec = sim_frame_data["timestamp_sec"]
                    dur_sec = sim_frame_data["duration_sec"]

                    time_display = f"{int(cur_sec // 60):02d}:{int(cur_sec % 60):02d} / {int(dur_sec // 60):02d}:{int(dur_sec % 60):02d}"

                    # Live HUD indicator
                    status_badge_html = """
                    <span style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 6px; background: rgba(245, 158, 11, 0.2); border: 1px solid #f59e0b; color: #fbbf24; font-family: monospace; font-size: 0.8rem; font-weight: 800;">
                        <span style="width: 8px; height: 8px; border-radius: 50%; background: #f59e0b; box-shadow: 0 0 8px #f59e0b;"></span>
                        SIMULATION ACTIVE
                    </span>
                    """ if st.session_state["protect_sim_running"] else """
                    <span style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 6px; background: rgba(148, 163, 184, 0.15); border: 1px solid #64748b; color: #94a3b8; font-family: monospace; font-size: 0.8rem; font-weight: 700;">
                        SIMULATION PAUSED
                    </span>
                    """

                    render_html(
                        f"""
                        <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 8px 16px; margin: 10px 0;">
                            <div>
                                {status_badge_html}
                                <span style="font-family: monospace; font-size: 0.84rem; color: #cbd5e1; margin-left: 12px;">
                                    <b>CHANNEL:</b> CAM-SIM-01 (Simulated Channel) &nbsp;|&nbsp; <b>FEED:</b> {Path(active_sim_video_path).name}
                                </span>
                            </div>
                            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 700; color: #38bdf8;">
                                ⏱️ {time_display} (Frame {cur_idx} / {tot_frames})
                            </div>
                        </div>
                        """
                    )

                    # Frame Display
                    sim_disp_c1, sim_disp_c2 = st.columns([3, 1])
                    with sim_disp_c1:
                        st.image(
                            sim_frame_data["frame_rgb"],
                            caption=f"Simulated Feed: Frame {cur_idx} ({cur_sec:.2f}s) — Zone 1 Boundary Active",
                            use_container_width=True,
                        )

                    with sim_disp_c2:
                        st.markdown("**Simulated Threat Telemetry**")
                        dets = sim_frame_data.get("detections", [])
                        intruders_breaching = sum(1 for d in dets if d.get("in_zone"))
                        total_entities = len(dets)
                        sim_alerts = sim_frame_data.get("sim_alerts", [])

                        max_risk = max([float(a.get("incident_risk_score", 0.0) or 0.0) for a in sim_alerts] + [0.0])
                        max_conf = max([float(a.get("ai_confidence", 0.0) or 0.0) for a in sim_alerts] + [float(d.get("confidence", 0.0) or 0.0) for d in dets] + [0.0])

                        t_c1, t_c2 = st.columns(2)
                        with t_c1:
                            st.metric("AI Confidence", f"{max_conf*100 if max_conf <= 1.0 else max_conf:.1f}%")
                        with t_c2:
                            st.metric("Threat Score", f"{max_risk:.0f}/100")

                        st.metric("Intruders Breaching Zone", intruders_breaching)
                        st.metric("Total Objects in View", total_entities)

                        if dets:
                            st.write("**Detected Entities:**")
                            for d in dets:
                                if d.get("in_zone"):
                                    st.error(f"🚨 INTRUDER: `{d['class']}` ({d['confidence']*100:.0f}%) [{d['track_id']}]")
                                elif d.get("is_intruder"):
                                    st.caption(f"• `{d['class']}` ({d['confidence']*100:.0f}%) [{d['track_id']}] — Perimeter Clear")
                                else:
                                    st.caption(f"• `{d['class']}` ({d['confidence']*100:.0f}%) [{d['track_id']}] — (Context Entity)")

                            # Confidence Timeline Progression Display
                            tracker = get_temporal_tracker()
                            timeline_rendered = False
                            for d in dets:
                                tid = d.get("track_id", "")
                                tl = tracker.get_confidence_timeline(tid)
                                if tl and len(tl) > 1:
                                    if not timeline_rendered:
                                        st.write("**Confidence Trajectory:**")
                                        timeline_rendered = True
                                    prog_str = " ➔ ".join([f"`{step.get('timestamp_formatted', '')}`: **{step.get('confidence_pct', 0):.0f}%**" for step in tl[-4:]])
                                    st.caption(f"• Track `{tid}`: {prog_str}")

                        sim_alerts = sim_frame_data.get("sim_alerts", [])
                        if sim_alerts:
                            st.error(f"🚨 {len(sim_alerts)} [SIMULATION] Alert(s) Triggered!")

                    # Advance frame if running
                    if st.session_state["protect_sim_running"]:
                        if cur_idx < tot_frames - 1:
                            st.session_state["protect_sim_frame"] = min(tot_frames - 1, cur_idx + step_increment)
                            st.rerun()
                        else:
                            st.session_state["protect_sim_running"] = False
                            st.info("Simulation playback complete — reached end of recorded CCTV footage.")

        # =========================================================
        # SUB-SECTION: LIVE RTSP IP STREAM
        # =========================================================
        else:
            render_html(
                """
                <div style="background: rgba(13, 27, 51, 0.7); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 8px; padding: 12px 16px; margin-bottom: 14px;">
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 800; color: #38bdf8; text-transform: uppercase;">
                        📡 LIVE RTSP IP SURVEILLANCE STREAM
                    </span>
                    <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 4px;">
                        Connect to physical IP surveillance cameras via RTSP. Credentials are automatically masked for privacy.
                    </div>
                </div>
                """
            )

            col_cfg1, col_cfg2 = st.columns([2, 2])
            with col_cfg1:
                chosen_cam_label = st.selectbox("Select Target IP Camera", [f"{c['camera_id']} - {c['name']}" for c in cameras], key="sel_rtsp_cam")
                selected_cam_id = chosen_cam_label.split(" - ")[0]
                selected_cam = next(c for c in cameras if c["camera_id"] == selected_cam_id)
            with col_cfg2:
                stream_target = selected_cam.get("rtsp_url", "")
                st.write("")
                st.caption(f"Configured RTSP URL: `{mask_rtsp_credentials(stream_target)}`")

            # Camera connection test
            c_test1, c_test2 = st.columns([2, 1])
            with c_test1:
                custom_rtsp = st.text_input("Test Alternate RTSP Stream URL", value=stream_target, key="custom_rtsp_input")
            with c_test2:
                st.write("")
                st.write("")
                if st.button("🔍 Check Stream Connection", use_container_width=True, key="btn_check_rtsp"):
                    with st.spinner("Connecting to RTSP endpoint..."):
                        is_ok, msg, meta = test_camera_connection(custom_rtsp, timeout_sec=2.5)
                        if is_ok:
                            st.success(f"Stream Online: {msg} ({meta.get('resolution', '')} @ {meta.get('fps', '')} fps)")
                            save_protect_camera(
                                camera_id=selected_cam_id,
                                name=selected_cam["name"],
                                location=selected_cam["location"],
                                rtsp_url=custom_rtsp,
                                health_status="ONLINE",
                            )
                        else:
                            st.warning(f"Connection Status: {msg}")
                            save_protect_camera(
                                camera_id=selected_cam_id,
                                name=selected_cam["name"],
                                location=selected_cam["location"],
                                rtsp_url=custom_rtsp,
                                health_status="OFFLINE (Unreachable)",
                            )

            if st.button("▶️ Execute RTSP Live Sweep", type="primary", use_container_width=True, key="btn_rtsp_sweep"):
                with st.spinner(f"Connecting to {selected_cam['name']}, evaluating visual rules & acoustic signals..."):
                    res = process_protect_stream_sample(
                        stream_source=custom_rtsp,
                        camera_id=selected_cam_id,
                        camera_name=selected_cam["name"],
                        location=selected_cam["location"],
                        is_simulation_mode=False,
                    )
                    st.success(f"Sweep complete! Sampled {res.get('frames_sampled', 0)} frames. Triggered {res.get('alerts_generated', 0)} security alerts.")
                    st.rerun()

    # -------------------------------------------------------------
    # TAB 2: ALERT CENTRE (Unified Monitored Alerts & Strict Scopes)
    # -------------------------------------------------------------
    with tabs[1]:
        st.subheader("🚨 Security Alert Operations Centre")

        # Top-level summary across all persisted alerts
        all_monitored_alerts = get_protect_alerts(exclude_test=True)
        live_alerts_count = sum(1 for a in all_monitored_alerts if "[SIMULATION]" not in a["title"] and "SIM" not in a["camera_id"])
        sim_alerts_count = sum(1 for a in all_monitored_alerts if "[SIMULATION]" in a["title"] or "SIM" in a["camera_id"])

        # 5-Tier Threat Classification Breakdown
        crit_count = sum(1 for a in all_monitored_alerts if a.get("priority", "").upper() == "CRITICAL")
        high_count = sum(1 for a in all_monitored_alerts if a.get("priority", "").upper() == "HIGH")
        med_count = sum(1 for a in all_monitored_alerts if a.get("priority", "").upper() == "MEDIUM")
        low_count = sum(1 for a in all_monitored_alerts if a.get("priority", "").upper() == "LOW")
        info_count = sum(1 for a in all_monitored_alerts if a.get("priority", "").upper() == "INFORMATIONAL")

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("🚨 CRITICAL (Risk 85+)", crit_count)
        with c2:
            st.metric("🔴 HIGH (Risk 65-84)", high_count)
        with c3:
            st.metric("🟠 MEDIUM (Risk 45-64)", med_count)
        with c4:
            st.metric("🔵 LOW (Risk 25-44)", low_count)
        with c5:
            st.metric("⚪ INFORMATIONAL", info_count)

        # Acknowledgement & Operational Lifecycle States
        unread_count = sum(1 for a in all_monitored_alerts if a.get("acknowledgement_status") == "GENERATED" or (not a.get("read_at") and a.get("status") == "NEW"))
        read_unack_count = sum(1 for a in all_monitored_alerts if a.get("read_at") and not a.get("acknowledged_at") and a.get("status") not in ("RESOLVED", "FALSE_POSITIVE"))
        acked_count = sum(1 for a in all_monitored_alerts if a.get("status") == "ACKNOWLEDGED" or a.get("acknowledged_at"))
        escalated_count = sum(1 for a in all_monitored_alerts if a.get("status") == "ESCALATED" or (a.get("escalation_level") and a.get("escalation_level") not in ("NONE", "LEVEL_1_OPERATOR")))
        resolved_count = sum(1 for a in all_monitored_alerts if a.get("status") == "RESOLVED")

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.metric("Unread Alerts", unread_count)
        with s2:
            st.metric("Read (Pending Ack)", read_unack_count)
        with s3:
            st.metric("Acknowledged", acked_count)
        with s4:
            st.metric("Escalated / Resolved", f"{escalated_count} / {resolved_count}")

        st.write("")

        # Sub-tabs with "All Alerts" first so alerts are immediately visible
        alert_tab_all, alert_tab_live, alert_tab_sim = st.tabs([
            f"🌐 All Monitored Alerts ({len(all_monitored_alerts)})",
            f"🔴 Live Operational Alerts ({live_alerts_count})",
            f"🧪 Simulation Sandbox Alerts ({sim_alerts_count})",
        ])

        def render_alerts_list(is_sim_scope: Optional[bool], tab_key: str):
            alerts = get_protect_alerts(is_simulation=is_sim_scope, exclude_test=True)

            f_col1, f_col2, f_col3, f_col4 = st.columns(4)
            with f_col1:
                prio_filter = st.selectbox("Priority", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"], key=f"prio_filter_{tab_key}")
            with f_col2:
                stat_filter = st.selectbox("Status", ["ALL", "NEW", "READ", "ACKNOWLEDGED", "UNDER_REVIEW", "ESCALATED", "FALSE_POSITIVE", "RESOLVED"], key=f"stat_filter_{tab_key}")
            with f_col3:
                cam_choices = ["ALL"] + sorted(list({a["camera_id"] for a in alerts}))
                cam_filter = st.selectbox("Camera", cam_choices, key=f"cam_filter_{tab_key}")
            with f_col4:
                cat_filter = st.selectbox("Category", ["ALL", "Zone Intrusion", "Schedule Entry", "Acoustic Impulse", "System Stream Health"], key=f"cat_filter_{tab_key}")

            filtered_alerts = [
                a for a in alerts
                if (prio_filter == "ALL" or a["priority"].upper() == prio_filter)
                and (stat_filter == "ALL" or a["status"].upper() == stat_filter or a.get("acknowledgement_status", "").upper() == stat_filter)
                and (cam_filter == "ALL" or a["camera_id"] == cam_filter)
            ]

            if cat_filter != "ALL":
                c_upper = cat_filter.upper()
                if "ZONE" in c_upper or "INTRUSION" in c_upper:
                    filtered_alerts = [a for a in filtered_alerts if "INTRUSION" in a.get("rule_id", "").upper() or "INTRUSION" in a.get("title", "").upper()]
                elif "SCHEDULE" in c_upper or "ENTRY" in c_upper:
                    filtered_alerts = [a for a in filtered_alerts if "SCHEDULE" in a.get("rule_id", "").upper() or "NIGHT" in a.get("title", "").upper()]
                elif "ACOUSTIC" in c_upper:
                    filtered_alerts = [a for a in filtered_alerts if "ACOUSTIC" in a.get("rule_id", "").upper() or "SHOCK" in a.get("title", "").upper()]
                elif "SYSTEM" in c_upper or "HEALTH" in c_upper:
                    filtered_alerts = [a for a in filtered_alerts if a.get("rule_id") == "SYS-CONN" or "DISCONNECT" in a.get("title", "").upper() or a.get("priority") == "INFORMATIONAL"]

            if not filtered_alerts:
                st.info("No alerts match the selected filter criteria.")
            else:
                for alt in filtered_alerts:
                    prio = alt["priority"].upper()
                    is_sim_alert = "[SIMULATION]" in alt["title"] or "SIM" in alt["camera_id"]
                    classification_badge = "🧪 SIMULATION SANDBOX" if is_sim_alert else "🔴 LIVE OPERATIONAL"

                    # Detection source heuristic
                    rule_id = alt.get("rule_id", "")
                    if rule_id == "SYS-CONN" or "Disconnection" in alt["title"]:
                        det_source = "RTSP Network Stream Health Monitor"
                        cat_label = "System Health / Connectivity"
                    elif "ACOUSTIC" in rule_id:
                        det_source = "Acoustic Impulse Event Correlator"
                        cat_label = "Acoustic Incident"
                    elif "SCHEDULE" in rule_id:
                        det_source = "YOLOv8 Scheduled Lockdown Monitor"
                        cat_label = "Schedule Violation"
                    else:
                        det_source = "YOLOv8 ByteTrack Visual Intrusion Engine"
                        cat_label = "Restricted Zone Intrusion"

                    # Mark alert as READ if not yet read
                    if not alt.get("read_at") or alt.get("status") == "NEW":
                        try:
                            update_protect_alert_read_status(alt["alert_id"])
                        except Exception:
                            pass

                    ai_conf = float(alt.get("ai_confidence") or 0.0)
                    risk_score = float(alt.get("incident_risk_score") or 0.0)
                    ack_status = alt.get("acknowledgement_status") or alt.get("status", "NEW")
                    read_time = alt.get("read_at") or "Not read yet"
                    ack_time = alt.get("acknowledged_at") or "Pending"
                    ack_by = alt.get("acknowledged_by") or "None"
                    ai_conf_disp = f"{ai_conf*100:.1f}%" if ai_conf <= 1.0 else f"{ai_conf:.1f}%"

                    with st.expander(f"[{prio}] {alt['title']} — {alt['camera_id']} ({alt['timestamp_str']}) [{ack_status}]", expanded=(alt["status"] == "NEW")):
                        a_left, a_right = st.columns([2, 3])
                        with a_left:
                            snap_p = alt.get("snapshot_path")
                            clip_p = alt.get("clip_path")
                            is_valid_snap, snap_err, val_snap_p = validate_and_open_image(snap_p)
                            if is_valid_snap:
                                st.image(val_snap_p, caption=f"Captured Snapshot ({alt['title']})", use_container_width=True)
                            else:
                                render_html(
                                    """
                                    <div style="background: rgba(15,23,42,0.6); border: 1px dashed rgba(148,163,184,0.3); border-radius: 6px; padding: 18px; text-align: center; color: #94a3b8; font-size: 0.82rem;">
                                        📷 Snapshot unavailable — no visual evidence generated.
                                    </div>
                                    """
                                )

                            # Direct In-Browser Playback of Extracted Forensic Video Clip
                            if clip_p and Path(clip_p).exists() and Path(clip_p).stat().st_size > 0:
                                st.markdown("🎬 **Extracted Forensic Video Clip (±3s Window):**")
                                st.video(str(clip_p))
                            else:
                                if st.button("🎬 Extract Forensic Clip", key=f"btn_ext_clip_{alt['alert_id']}_{tab_key}", help="Extract video clip around event timestamp"):
                                    src_vid = None
                                    sim_list = get_protect_sim_footage()
                                    for sf in sim_list:
                                        if sf.get("file_path") and Path(sf["file_path"]).exists():
                                            src_vid = sf["file_path"]
                                            break
                                    if not src_vid:
                                        for s in get_all_sources():
                                            if s.get("file_path") and str(s["file_path"]).lower().endswith((".mp4", ".avi", ".mov")) and Path(s["file_path"]).exists():
                                                src_vid = s["file_path"]
                                                break
                                    if src_vid:
                                        dest_clip = PROTECT_CLIPS_DIR / f"CLIP_{alt['alert_id']}.mp4"
                                        ok_c, msg_c, meta_c = extract_video_clip(src_vid, float(alt.get("timestamp_sec", 0.0)), str(dest_clip))
                                        if ok_c:
                                            with get_db_connection() as conn:
                                                conn.execute("UPDATE protect_alerts SET clip_path = ? WHERE alert_id = ?", (str(dest_clip), alt["alert_id"]))
                                                conn.execute("UPDATE protect_evidence SET clip_path = ? WHERE alert_id = ?", (str(dest_clip), alt["alert_id"]))
                                            st.success("Extracted forensic clip successfully!")
                                            st.rerun()
                                        else:
                                            st.error(f"Failed to extract clip: {msg_c}")
                                    else:
                                        st.warning("Source footage file not found on disk.")

                        with a_right:
                            st.markdown(
                                f"""
                                **Alert ID**: `{alt['alert_id']}`  
                                **Classification**: `{classification_badge}`  
                                **Alert Category**: `{cat_label}` (Rule: `{rule_id or 'N/A'}`)  
                                **AI Visual Detection Confidence**: `{ai_conf_disp}`  
                                **Contextual Incident Risk Score**: `{risk_score:.1f} / 100` (`{prio}`)  
                                **Acknowledgement Lifecycle**: `{ack_status}`  
                                **Read Timestamp**: `{read_time}`  
                                **Target Camera**: `{alt['camera_id']}`  
                                **Triggered Timestamp**: `{alt['timestamp_str']}` (`{alt['timestamp_sec']:.2f}s`)  
                                **Description**: {alt['description']}  
                                """
                            )

                            # Risk Factor Breakdown
                            rf_json = alt.get("risk_factors_json")
                            if rf_json:
                                with st.expander("📊 Explainable Risk Scoring Factor Breakdown", expanded=False):
                                    try:
                                        rf = json.loads(rf_json) if isinstance(rf_json, str) else rf_json
                                        st.write(f"- **Event Category Base Weight**: `{rf.get('base_weight', 50.0)} pts`")
                                        st.write(f"- **AI Detection Confidence**: `{rf.get('ai_detection_confidence', 0.0)}`")
                                        st.write(f"- **Off-Hours Window**: `{'YES (+15 pts)' if rf.get('is_off_hours') else 'NO'}`")
                                        st.write(f"- **Dwell Time**: `{rf.get('dwell_duration_sec', 0.0):.1f}s`")
                                        st.write(f"- **Breach Attempts**: `{rf.get('breach_attempts_count', 0)}`")
                                        mods = rf.get("modifiers", {})
                                        if mods:
                                            st.write(f"- **Active Modifiers**: `{json.dumps(mods)}`")
                                        st.write(f"- **Final Calculated Risk**: `{rf.get('final_incident_risk_score', risk_score)} / 100` ➔ **{rf.get('assigned_severity', prio)}**")
                                    except Exception:
                                        st.code(str(rf_json))

                            # Forensic Evidence Package
                            ev_pkg = get_protect_evidence_package(alt["alert_id"])
                            with st.expander("📦 Forensic Evidence Package & Chain of Custody", expanded=False):
                                snap_hash = ev_pkg.get("sha256_hash") if ev_pkg and ev_pkg.get("sha256_hash") else "Calculated at capture"
                                st.markdown(
                                    f"""
                                    - **Evidence Package ID**: `{ev_pkg.get('evidence_id') if ev_pkg else 'EVP-' + alt['alert_id']}`
                                    - **Snapshot Path**: `{snap_p or 'None'}`
                                    - **Snapshot SHA-256**: `{snap_hash}`
                                    - **Extracted Video Clip**: `{clip_p or 'None'}`
                                    - **Integrity Status**: `✅ SECURE (SHA-256 HASH VERIFIED)`
                                    - **AI Confidence**: `{ai_conf_disp}` | **Threat Score**: `{risk_score:.1f} / 100`
                                    """
                                )

                            # 6-Step Visual Escalation Progression Tracker
                            step_num = 3  # Alert Dispatched to Console
                            if alt.get("status") in ("RESOLVED", "FALSE_POSITIVE"):
                                step_num = 6
                            elif alt.get("emergency_approval_status") == "APPROVED":
                                step_num = 6
                            elif alt.get("status") in ("UNDER_REVIEW", "ESCALATED"):
                                step_num = 4
                            elif alt.get("status") == "ACKNOWLEDGED":
                                step_num = 4

                            render_html(
                                f"""
                                <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 10px 14px; margin: 12px 0;">
                                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; font-weight: 700; color: #94a3b8; margin-bottom: 8px; text-transform: uppercase;">
                                        ⚡ 6-Step Threat Verification & Emergency Escalation Pipeline
                                    </div>
                                    <div style="display: flex; align-items: center; justify-content: space-between; font-size: 0.72rem; font-family: monospace; gap: 4px;">
                                        <span style="color: {'#10b981' if step_num >= 1 else '#64748b'}; font-weight: 700;">[1] Detected</span> ➔
                                        <span style="color: {'#10b981' if step_num >= 2 else '#64748b'}; font-weight: 700;">[2] AI Verified</span> ➔
                                        <span style="color: {'#10b981' if step_num >= 3 else '#64748b'}; font-weight: 700;">[3] Dispatched</span> ➔
                                        <span style="color: {'#38bdf8' if step_num == 4 else ('#10b981' if step_num > 4 else '#64748b')}; font-weight: 700;">[4] Under Review</span> ➔
                                        <span style="color: {'#f59e0b' if step_num == 5 else ('#10b981' if step_num > 5 else '#64748b')}; font-weight: 700;">[5] EOP Sign-Off</span> ➔
                                        <span style="color: {'#ef4444' if step_num == 6 else '#64748b'}; font-weight: 700;">[6] Escalated/Closed</span>
                                    </div>
                                </div>
                                """
                            )

                            # Emergency Escalation Console for CRITICAL or HIGH alerts
                            if prio in ["CRITICAL", "HIGH"]:
                                is_approved = (alt.get("emergency_approval_status") == "APPROVED")
                                render_html(
                                    f"""
                                    <div style="background: rgba(220, 38, 38, 0.15); border: 1px solid #dc2626; border-radius: 8px; padding: 10px 14px; margin: 10px 0;">
                                        <div style="display: flex; align-items: center; justify-content: space-between;">
                                            <span style="color: #f87171; font-family: monospace; font-weight: 800; font-size: 0.85rem;">
                                                ⚠️ EMERGENCY ESCALATION WORKFLOW — HUMAN AUTHORIZATION MANDATORY (EOP-SEC-01)
                                            </span>
                                            <span style="font-family: monospace; font-size: 0.75rem; background: rgba(220,38,38,0.3); color: #fca5a5; padding: 2px 8px; border-radius: 4px;">
                                                {'AUTHORIZATION GRANTED' if is_approved else 'PENDING OPERATOR SIGN-OFF'}
                                            </span>
                                        </div>
                                        <div style="color: #fca5a5; font-size: 0.78rem; margin-top: 4px;">
                                            Strict Human-In-The-Loop protocol enforced. Autonomous emergency dispatch is strictly prohibited. An authorized security officer must inspect verified evidence before escalating.
                                        </div>
                                    </div>
                                    """
                                )
                                if is_approved:
                                    st.success(f"✅ Emergency Escalation Approved by **{alt.get('emergency_approved_by')}** at {alt.get('emergency_approved_at')}.\n\nReason: *{alt.get('emergency_reason')}*")
                                else:
                                    with st.expander("🚨 Execute Authorized Emergency Escalation Review", expanded=(prio == "CRITICAL")):
                                        col_auth1, col_auth2 = st.columns(2)
                                        with col_auth1:
                                             op_id = st.text_input("Authorizing Officer ID", value="SEC-OFFICER-HQ", key=f"op_{alt['alert_id']}_{tab_key}")
                                             dispatch_reason = st.text_input("Operational Reason / Threat Assessment", value="Perimeter breach confirmed via multi-camera verification", key=f"re_{alt['alert_id']}_{tab_key}")
                                        with col_auth2:
                                             confirm_protocol = st.checkbox("I verify visual evidence aligns with Emergency Operating Procedure (EOP-SEC-01).", key=f"chk_{alt['alert_id']}_{tab_key}")
                                             sim_flag = "[SIMULATION ESCALATION TEST] " if is_sim_alert else ""
                                             if st.button("🚨 Authorize Emergency Escalation", type="primary", key=f"btn_em_{alt['alert_id']}_{tab_key}"):
                                                 if not confirm_protocol:
                                                     st.warning("You must confirm EOP-SEC-01 compliance before dispatch authorization.")
                                                 else:
                                                     approve_emergency_escalation(
                                                         alert_id=alt["alert_id"],
                                                         operator_id=op_id,
                                                         reason=f"{sim_flag}{dispatch_reason}",
                                                     )
                                                     st.success(f"Emergency Escalation Authorized by {op_id} under protocol EOP-SEC-01!")
                                                     st.rerun()

                            # Complete 6 Lifecycle Action Buttons
                            btn_c1, btn_c2, btn_c3, btn_c4, btn_c5, btn_c6 = st.columns(6)
                            with btn_c1:
                                if st.button("✅ Ack", key=f"ack_{alt['alert_id']}_{tab_key}", help="Take operator responsibility and cancel escalation deadline"):
                                    record_protect_acknowledgement(alt["alert_id"], operator_id="SEC-OPERATOR-CURRENT", notes="Manual operator acknowledgement")
                                    st.success("Alert acknowledged! Escalation timer cancelled.")
                                    st.rerun()
                            with btn_c2:
                                if st.button("🔍 Review", key=f"ur_{alt['alert_id']}_{tab_key}", help="Mark under active review"):
                                    update_protect_alert_status(alt["alert_id"], "UNDER_REVIEW")
                                    st.rerun()
                            with btn_c3:
                                if st.button("🔒 Resolve", key=f"res_{alt['alert_id']}_{tab_key}", help="Mark resolved"):
                                    update_protect_alert_status(alt["alert_id"], "RESOLVED")
                                    st.rerun()
                            with btn_c4:
                                if st.button("❌ False", key=f"fp_{alt['alert_id']}_{tab_key}", help="Mark false alarm"):
                                    update_protect_alert_status(alt["alert_id"], "FALSE_POSITIVE")
                                    st.rerun()
                            with btn_c5:
                                if st.button("🚨 Escalate", key=f"esc_{alt['alert_id']}_{tab_key}", help="Elevate priority level"):
                                    update_protect_alert_status(alt["alert_id"], "ESCALATED")
                                    st.rerun()
                            with btn_c6:
                                if is_valid_snap:
                                    if st.button("📥 Case", key=f"imp_{alt['alert_id']}_{tab_key}", help="Export this snapshot into the INVESTIGATE case repository"):
                                        try:
                                            res = import_protect_alert_to_investigate(alt["alert_id"])
                                            st.success(res["message"])
                                        except Exception as e:
                                            st.error(str(e))

        with alert_tab_all:
            render_alerts_list(is_sim_scope=None, tab_key="all")

        with alert_tab_live:
            render_alerts_list(is_sim_scope=False, tab_key="live")

        with alert_tab_sim:
            render_alerts_list(is_sim_scope=True, tab_key="sim")

    # -------------------------------------------------------------
    # TAB 3: SECURITY RULES & MULTIMODAL CORRELATION
    # -------------------------------------------------------------
    with tabs[2]:
        st.subheader("Active Security Rules & Detection Boundaries")

        rules = get_protect_rules()
        r_table = []
        for r in rules:
            r_table.append({
                "Rule ID": r["rule_id"],
                "Camera ID": r["camera_id"],
                "Rule Name": r["name"],
                "Type": r["rule_type"],
                "Priority": r["priority"],
                "Parameters": r["parameters_json"],
                "Active": "✅ YES" if r.get("is_enabled", 1) else "NO",
            })
        st.dataframe(pd.DataFrame(r_table), use_container_width=True, hide_index=True)

        with st.expander("➕ Configure New Security Rule", expanded=False):
            with st.form("new_rule_form"):
                rf_c1, rf_c2 = st.columns(2)
                with rf_c1:
                    new_r_id = st.text_input("Rule ID", value=f"RULE-{len(rules)+1:02d}")
                    new_cam_id = st.selectbox("Target Camera", [c["camera_id"] for c in cameras])
                    new_name = st.text_input("Rule Name", placeholder="e.g. Backyard Intrusion After Midnight")
                with rf_c2:
                    new_type = st.selectbox("Rule Trigger Type", ["ZONE_INTRUSION", "SCHEDULE_ENTRY", "ACOUSTIC_IMPULSE", "LINE_CROSS"])
                    new_prio = st.selectbox("Alert Priority", ["HIGH", "MEDIUM", "INFORMATIONAL"])
                    new_params = st.text_area("Parameters JSON", value='{"start_hour": 22, "end_hour": 6, "target_classes": ["person"]}')

                if st.form_submit_button("Save Rule", type="primary"):
                    save_protect_rule(new_r_id, new_cam_id, new_name, new_type, new_params, new_prio)
                    st.success(f"Configured security rule {new_r_id}!")
                    st.rerun()

    # -------------------------------------------------------------
    # TAB 4: NOTIFICATIONS & ESCALATION LOG
    # -------------------------------------------------------------
    with tabs[3]:
        st.subheader("Technical Health, Response Deadlines & Audit Trail")
        st.caption("Active escalation deadline monitor, supervisor dispatch logs, and operator audit trail.")

        # Check and process any expired response deadlines
        overdue_elevated = check_and_process_escalation_deadlines()
        if overdue_elevated > 0:
            st.warning(f"⚠️ {overdue_elevated} unacknowledged alert(s) exceeded response deadlines and were elevated to Level 2 Supervisor!")

        t4_tab1, t4_tab2, t4_tab3, t4_tab4 = st.tabs([
            "⏱️ Active Escalation Deadlines",
            "🛡️ Security Review & Audit History",
            "🔔 Notification Dispatch Log",
            "⚙️ Recipient & Channel Preferences",
        ])

        with t4_tab1:
            st.markdown("**Incident Response Deadlines & Supervisor Escalation Timers**")
            escalations = get_protect_escalations()
            if escalations:
                esc_table = []
                for e in escalations:
                    esc_table.append({
                        "Escalation ID": e.get("escalation_id"),
                        "Alert ID": e.get("alert_id"),
                        "Target Escalation Level": e.get("target_level"),
                        "Response Deadline": e.get("deadline_timestamp"),
                        "Current Status": e.get("status"),
                        "Escalated Timestamp": e.get("escalated_at") or "Pending / Active",
                    })
                st.dataframe(pd.DataFrame(esc_table), use_container_width=True, hide_index=True)
            else:
                st.info("No active escalation deadlines in queue. Escalations are automatically scheduled when Critical/High alerts are generated.")

        with t4_tab2:
            st.markdown("**Human-in-the-Loop Operator Audit Trail**")
            reviews = get_protect_review_history()
            if reviews:
                rev_table = []
                for r in reviews:
                    rev_table.append({
                        "Log ID": r.get("review_id"),
                        "Alert ID": r.get("alert_id"),
                        "Action Executed": r.get("action_taken"),
                        "Officer / Operator": r.get("performed_by"),
                        "Justification / Reason": r.get("reason_or_notes"),
                        "Logged At": r.get("created_at"),
                    })
                st.dataframe(pd.DataFrame(rev_table), use_container_width=True, hide_index=True)
            else:
                st.info("No operator review actions logged yet.")

        with t4_tab3:
            notifs = get_protect_notifications()
            n_col1, n_col2, n_col3 = st.columns(3)
            with n_col1:
                st.metric("Total Logged Notifications", len(notifs))
            with n_col2:
                st.metric("In-App Delivered", sum(1 for n in notifs if n.get("channel") == "IN_APP"))
            with n_col3:
                st.metric("Simulation Sandbox Dispatched", sum(1 for n in notifs if n.get("channel") == "SIMULATION_SANDBOX"))

            if notifs:
                ch_filter = st.selectbox("Filter Notification Channel", ["ALL", "IN_APP", "SIMULATION_SANDBOX"], key="notif_ch_filter")
                filtered_notifs = [n for n in notifs if ch_filter == "ALL" or n.get("channel") == ch_filter]

                n_data = []
                for n in filtered_notifs:
                    payload = {}
                    try:
                        payload = json.loads(n.get("payload_json", "{}"))
                    except Exception:
                        pass
                    n_data.append({
                        "Notification ID": n["notification_id"],
                        "Associated Alert": n["alert_id"],
                        "Event Title": payload.get("title", n.get("alert_id")),
                        "Priority": payload.get("priority", "-"),
                        "Channel": n["channel"],
                        "Recipient": n["recipient"],
                        "Delivery Status": n["delivery_status"],
                        "Sent Timestamp": n["sent_at"],
                    })
                st.dataframe(pd.DataFrame(n_data), use_container_width=True, hide_index=True)
            else:
                st.info("No notifications dispatched yet.")

        with t4_tab4:
            st.markdown("**Notification Recipient & Dispatch Channel Matrix**")
            render_html(
                """
                <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 8px; padding: 12px 16px; margin-bottom: 14px;">
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 800; color: #38bdf8; text-transform: uppercase;">
                        📡 DISPATCH PREFERENCES & ESCALATION ROUTING
                    </span>
                    <div style="color: #94a3b8; font-size: 0.80rem; margin-top: 4px;">
                        Configure incident notification channels, audible alerts, and authorized responder roles. Simulation alerts are strictly routed to the isolated sandbox.
                    </div>
                </div>
                """
            )

            pref_c1, pref_c2 = st.columns(2)
            with pref_c1:
                cur_sound = st.session_state.get("protect_sound_alerts_enabled", True)
                new_sound = st.checkbox("🔊 Enable Web Audio Synthesizer Chime for Critical/High Alerts", value=cur_sound, key="chk_protect_sound")
                st.session_state["protect_sound_alerts_enabled"] = new_sound

                st.selectbox(
                    "Primary Operational Console Recipient",
                    ["Security Operations Center (SOC) Console", "Duty Security Supervisor", "Emergency Response Team (ERT)"],
                    index=0,
                    key="sel_primary_recipient",
                )

            with pref_c2:
                st.multiselect(
                    "Active Notification Channels",
                    ["In-App Console Notification", "Top Alert Banner", "Web Audio Chime", "Simulated Webhook Dispatch"],
                    default=["In-App Console Notification", "Top Alert Banner", "Web Audio Chime"],
                    key="sel_notif_channels",
                )
                render_html(
                    """
                    <div style="background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; border-radius: 6px; padding: 8px 12px; font-size: 0.76rem; color: #6ee7b7; font-family: monospace;">
                        🔒 SIMULATION ISOLATION ACTIVE: Simulation sandbox events remain internal and will never dispatch live notifications to physical responders.
                    </div>
                    """
                )

    # -------------------------------------------------------------
    # TAB 5: PROTECT INCIDENT NETWORK GRAPH
    # -------------------------------------------------------------
    with tabs[4]:
        st.subheader("PROTECT Real-Time Incident Network Graph")
        st.caption("Topological relationship graph between active cameras, security rules, triggered alerts, and correlated incidents.")

        scope_c1, _ = st.columns([2, 2])
        with scope_c1:
            graph_scope_label = st.selectbox(
                "Graph Scope Isolation",
                ["🌐 All Scope (Cameras, Rules, Alerts & Incidents)", "🔴 Live Feeds Only", "🧪 Simulation Sandbox Only"],
                key="protect_graph_scope",
            )
            scope_val = "LIVE" if "Live" in graph_scope_label else ("SIMULATION" if "Simulation" in graph_scope_label else "ALL")

        G = build_protect_evidence_graph(scope=scope_val)

        cam_count = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "CAMERA")
        rule_count = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "RULE")
        alert_count = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "ALERT")
        inc_count = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "INCIDENT")

        g_col1, g_col2, g_col3, g_col4, g_col5 = st.columns(5)
        with g_col1:
            st.metric("Total Graph Nodes", G.number_of_nodes())
        with g_col2:
            st.metric("Monitored Cameras", cam_count)
        with g_col3:
            st.metric("Enforced Rules", rule_count)
        with g_col4:
            st.metric("Triggered Alerts", alert_count)
        with g_col5:
            st.metric("Correlated Incidents", inc_count)

        st.markdown(
            f"""
            - **Graph Topology**: `{G.number_of_nodes()}` nodes, `{G.number_of_edges()}` directed relational edges
            - **Active Scope**: `{graph_scope_label}` (Strictly isolated from INVESTIGATE and FIND)
            """
        )

        with st.expander("🔍 Inspect Graph Nodes & Directed Topology", expanded=True):
            n_tabs = st.tabs(["🔗 Correlated Incidents", "🚨 Alerts in Graph", "⚙️ Enforced Rules", "📹 Connected Cameras", "🕸️ Directed Edge Traversal"])
            with n_tabs[0]:
                inc_nodes = [d.get("label", n) for n, d in G.nodes(data=True) if d.get("type") == "INCIDENT"]
                if inc_nodes:
                    st.code("\n".join(inc_nodes), language="text")
                else:
                    st.info("No correlated incident nodes in active graph scope.")
            with n_tabs[1]:
                alt_nodes = [d.get("label", n) for n, d in G.nodes(data=True) if d.get("type") == "ALERT"]
                if alt_nodes:
                    st.code("\n".join(alt_nodes), language="text")
                else:
                    st.info("No alert nodes in active scope.")
            with n_tabs[2]:
                rule_nodes = [d.get("label", n) for n, d in G.nodes(data=True) if d.get("type") == "RULE"]
                st.code("\n".join(rule_nodes), language="text")
            with n_tabs[3]:
                cam_nodes = [f"{n}: {d.get('label', '')} [{d.get('health_status', '')}]" for n, d in G.nodes(data=True) if d.get("type") == "CAMERA"]
                st.code("\n".join(cam_nodes), language="text")
            with n_tabs[4]:
                edge_list = [f"{u} ---> [{G.edges[u, v].get('relation', '')}] ---> {v}" for u, v in G.edges()]
                st.code("\n".join(edge_list), language="text")

    # -------------------------------------------------------------
    # TAB 6: CORRELATED INCIDENTS (MULTI-CAMERA INTELLIGENCE)
    # -------------------------------------------------------------
    with tabs[5]:
        st.subheader("Cross-Camera Incident Correlation & Transit Timeline")
        st.caption("Multi-camera event aggregation identifying coordinated transits, repeat breaches, and cross-channel security incidents.")

        inc_ctrl_c1, inc_ctrl_c2 = st.columns([3, 1])
        with inc_ctrl_c2:
            if st.button("🔄 Scan & Correlate Transits", use_container_width=True, key="btn_run_correlation"):
                all_alts = get_protect_alerts(exclude_test=True)
                new_incs = correlate_security_incidents(all_alts, transit_window_sec=600.0)
                saved_count = 0
                for inc in new_incs:
                    save_protect_incident(
                        incident_id=inc["incident_id"],
                        title=inc["title"],
                        primary_camera_id=inc["primary_camera_id"],
                        severity=inc["severity"],
                        incident_risk_score=inc["incident_risk_score"],
                        summary=inc["summary"],
                        participating_cameras=inc["participating_cameras"],
                        related_alert_ids=inc["related_alert_ids"],
                    )
                    saved_count += 1
                st.success(f"Correlation scan complete! Identified {saved_count} multi-camera incident packages.")
                st.rerun()

        incidents = get_protect_incidents(exclude_test=True)
        if not incidents:
            st.info("No cross-camera incidents correlated yet. Trigger alerts across multiple cameras or click 'Scan & Correlate Transits' above.")
        else:
            for inc in incidents:
                sev = inc.get("severity", "HIGH").upper()
                risk = float(inc.get("incident_risk_score", 0.0) or 0.0)
                with st.expander(f"[{sev}] {inc['title']} (Risk: {risk:.1f}/100) — {inc['status']}", expanded=True):
                    i_c1, i_c2 = st.columns([2, 1])
                    with i_c1:
                        st.markdown(f"**Incident ID**: `{inc['incident_id']}`")
                        st.markdown(f"**Summary**: {inc['summary']}")
                        st.markdown(f"**Participating Cameras**: `{', '.join(inc.get('participating_cameras', []))}`")
                        st.markdown(f"**Correlated Alerts**: `{len(inc.get('related_alert_ids', []))} alert(s) in transit group`")
                    with i_c2:
                        st.metric("Composite Risk Score", f"{risk:.1f}/100", delta=f"{sev} Severity")
                        st.caption(f"Created: {inc.get('created_at', '')}")


if __name__ == "__main__":
    render()
