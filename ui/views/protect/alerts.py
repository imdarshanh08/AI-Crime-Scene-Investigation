"""PROTECT ALERTS & RESPONSE: review and respond to stored alerts.

Each alert is an automated rule candidate, not a confirmed incident. Times are those stored by the pass (the
PROTECT pass wall clock, unverified). Responses (acknowledge, review, escalate, notes, emergency sign-off) are
local records made by a self-declared reviewer; nothing is sent outside the app (C2).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pandas as pd
import streamlit as st

from services.protect.protect_engine import import_protect_alert_to_investigate, validate_and_open_image
from storage.db_manager import (
    EscalationProcessingError,
    approve_emergency_escalation,
    check_and_process_escalation_deadlines,
    get_protect_acknowledgements,
    get_protect_alerts,
    get_protect_escalations,
    get_protect_evidence_package,
    get_protect_review_history,
    record_protect_acknowledgement,
    update_protect_alert_read_status,
    update_protect_alert_status,
)
from ui.views.protect import common as C

logger = logging.getLogger(__name__)

STATUSES = ["ALL", "NEW", "READ", "ACKNOWLEDGED", "UNDER_REVIEW", "ESCALATED", "FALSE_POSITIVE", "RESOLVED"]


def render_alerts(render_notifications_log: Callable[[], None]) -> None:
    st.caption(f"{C.NOT_CONFIRMED} Severity tiers come from a hand-set heuristic risk score, not a probability. "
               f"Times are as stored by each pass ({C.TIME_BASIS}).")
    r1, r2 = st.columns([2, 3])
    r1.text_input("Reviewer name (self-declared)", key="protect_reviewer_name", placeholder="Your name…",
                  help="Recorded with each action. It is not an authenticated identity.")
    try:
        overdue = check_and_process_escalation_deadlines()
    except (EscalationProcessingError, sqlite3.Error) as exc:
        # Shown and logged, not hidden. The reviewer can still see and answer the alerts below.
        logger.exception("PROTECT response-deadline processing failed")
        r2.error(f"Some response deadlines could not be processed and will be retried: {exc}")
        overdue = getattr(exc, "escalated", 0)
    if overdue > 0:
        r2.warning(f"{overdue} unacknowledged alert(s) passed their response deadline and were marked for supervisor "
                   "review. This is a local record; nothing was sent.")

    all_alerts = get_protect_alerts(exclude_test=True)
    live_n = sum(1 for a in all_alerts if not C.is_sim_alert(a))
    sim_n = len(all_alerts) - live_n
    m = st.columns(5)
    for col, (p, rng) in zip(m, [("CRITICAL", "85+"), ("HIGH", "65-84"), ("MEDIUM", "45-64"), ("LOW", "25-44"),
                                 ("INFORMATIONAL", "0-24")]):
        col.metric(f"{p} (risk {rng})", sum(1 for a in all_alerts if str(a.get("priority", "")).upper() == p))
    s = st.columns(4)
    s[0].metric("New / unread", sum(1 for a in all_alerts if a.get("status") == "NEW" or not a.get("read_at")))
    s[1].metric("Acknowledged", sum(1 for a in all_alerts if a.get("status") == "ACKNOWLEDGED" or a.get("acknowledged_at")))
    s[2].metric("Under review / escalated", sum(1 for a in all_alerts if a.get("status") in ("UNDER_REVIEW", "ESCALATED")))
    s[3].metric("Resolved / false positive", sum(1 for a in all_alerts if a.get("status") in ("RESOLVED", "FALSE_POSITIVE")))

    t_all, t_live, t_sim, t_notif, t_dead, t_hist = st.tabs([
        f"All alerts ({len(all_alerts)})", f"Live ({live_n})", f"Simulation sandbox ({sim_n})",
        "Notifications (local log)", "Response deadlines", "Review history"])
    with t_all:
        _alert_list(None, "all")
    with t_live:
        _alert_list(False, "live")
    with t_sim:
        _alert_list(True, "sim")
    with t_notif:
        render_notifications_log()
    with t_dead:
        _deadlines()
    with t_hist:
        _history()


def _alert_list(is_sim: Optional[bool], tab_key: str) -> None:
    alerts = get_protect_alerts(is_simulation=is_sim, exclude_test=True)
    f1, f2, f3, f4, f5 = st.columns([1, 1, 1, 1.4, 0.8])
    prio = f1.selectbox("Priority", ["ALL"] + C.PRIORITIES, key=f"prio_filter_{tab_key}")
    stat = f2.selectbox("Status", STATUSES, key=f"stat_filter_{tab_key}")
    cam = f3.selectbox("Camera", ["ALL"] + sorted({a["camera_id"] for a in alerts}), key=f"cam_filter_{tab_key}")
    cat = f4.selectbox("Category", ["ALL"] + sorted({C.alert_kind(a)[0] for a in alerts}), key=f"cat_filter_{tab_key}")
    limit = f5.selectbox("Show", [25, 50, 100, "All"], key=f"lim_filter_{tab_key}")
    shown = [a for a in alerts
             if (prio == "ALL" or str(a["priority"]).upper() == prio)
             and (stat == "ALL" or str(a["status"]).upper() == stat
                  or str(a.get("acknowledgement_status") or "").upper() == stat)
             and (cam == "ALL" or a["camera_id"] == cam)
             and (cat == "ALL" or C.alert_kind(a)[0] == cat)]
    if not shown:
        st.info("No alert matches these filters." if alerts else
                "No alert recorded yet. Alerts appear after a RECORDED replay or a LIVE pass raises a rule candidate.")
        return
    if limit != "All" and len(shown) > int(limit):
        st.caption(f"Showing the {limit} most recent of {len(shown)} matching alerts.")
        shown = shown[:int(limit)]
    for alt in shown:
        _alert_card(alt, tab_key)


def _alert_card(alt: Dict[str, Any], tab_key: str) -> None:
    aid = alt["alert_id"]
    prio = str(alt["priority"]).upper()
    sim = C.is_sim_alert(alt)
    kind, source = C.alert_kind(alt)
    state = alt.get("acknowledgement_status") or alt.get("status", "NEW")
    with st.expander(f"[{prio}] {alt['title']} — {alt['camera_id']} ({alt['timestamp_str']}) [{state}]", expanded=False):
        # Read state changes only on an explicit action: st.tabs renders every tab on each run, so marking on
        # render would set alerts read that nobody opened.
        if not alt.get("read_at") or alt.get("status") == "NEW":
            if st.button("Mark as read", key=f"mr_{aid}_{tab_key}"):
                try:
                    update_protect_alert_read_status(aid)
                except Exception as exc:
                    st.error(f"Could not mark the alert read: {exc}")
                else:
                    st.rerun()
        left, right = st.columns([2, 3])
        snap = alt.get("snapshot_path")
        ok_snap, _err, snap_p = validate_and_open_image(snap)
        with left:
            if ok_snap:
                st.image(snap_p, caption="Stored alert snapshot (annotated copy)", width="stretch")
            else:
                st.caption("No snapshot stored for this alert.")
            clip = alt.get("clip_path")
            if clip and Path(clip).is_file() and Path(clip).stat().st_size > 0:
                st.markdown("**Stored clip (about ±3 s around the sampled frame)**")
                from ui.components import video_preview

                video_preview(str(clip))   # PROTECT clips are mp4v; the preview plays an H.264 copy
            else:
                st.caption("No clip stored. Clips are cut at pass time from file sources only; live passes do not "
                           "record video.")
        with right:
            st.markdown(
                f"**Alert** `{aid}` · **{'SIMULATION SANDBOX' if sim else 'LIVE'}**  \n"
                f"**Severity**: {prio} (heuristic risk score {float(alt.get('incident_risk_score') or 0):.1f}/100)  \n"
                f"**Camera**: `{alt['camera_id']}`  \n"
                f"**Detection type**: {kind} (category `{alt.get('category') or 'n/a'}`, rule "
                f"`{alt.get('rule_id') or 'n/a'}`)  \n"
                f"**Produced by**: {source}  \n"
                f"**Detector score**: {C.detector_score_text(alt)}  \n"
                f"**Review status**: {alt.get('status')} (acknowledgement {alt.get('acknowledgement_status') or 'none'}; "
                f"acknowledged {alt.get('acknowledged_at') or 'no'} by {alt.get('acknowledged_by') or '-'})")
            st.caption(f"Original times as stored — pass clock: {alt.get('timestamp_str')} ({C.TIME_BASIS}); "
                       f"{float(alt.get('timestamp_sec') or 0):.2f} s into the sampled stream chunk; record created "
                       f"{alt.get('created_at')}. Not a verified event time.")
            st.caption(f"Description: {alt.get('description')}")
            if alt.get("reviewer_notes"):
                st.caption(f"Latest note: {alt['reviewer_notes']}")
            _risk_factors(alt)
            _evidence_package(alt, ok_snap, snap_p, tab_key)
            _actions(alt, tab_key, ok_snap)
            if prio in ("CRITICAL", "HIGH"):
                _emergency(alt, tab_key, sim)
            _incident_history(alt)


def _risk_factors(alt) -> None:
    raw = alt.get("risk_factors_json")
    if not raw:
        return
    with st.expander("Risk score factors (heuristic)", expanded=False):
        try:
            rf = json.loads(raw) if isinstance(raw, str) else raw
            st.write(f"- Category base weight: `{rf.get('base_weight', 50.0)} pts`")
            st.write(f"- Detector class score input: `{rf.get('ai_detection_confidence', 'none')}`")
            st.write(f"- Off-hours window: `{'yes (+15 pts)' if rf.get('is_off_hours') else 'no'}`")
            st.write(f"- Dwell: `{float(rf.get('dwell_duration_sec', 0.0) or 0):.1f} s` "
                     f"({rf.get('dwell_basis', 'basis not recorded')})")
            st.write(f"- Breach count: `{rf.get('breach_attempts_count', 0)}`")
            if rf.get("modifiers"):
                st.write(f"- Modifiers: `{json.dumps(rf['modifiers'])}`")
            st.write(f"- Result: `{rf.get('final_incident_risk_score', alt.get('incident_risk_score'))} / 100` → "
                     f"{rf.get('assigned_severity', alt.get('priority'))}")
        except Exception:
            st.code(str(raw))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _evidence_package(alt, ok_snap, snap_p, tab_key) -> None:
    aid = alt["alert_id"]
    pkg = get_protect_evidence_package(aid) or {}
    stored = str(pkg.get("sha256_hash") or "")
    with st.expander("Evidence package and integrity", expanded=False):
        st.markdown(f"- Package: `{pkg.get('evidence_id') or 'none recorded'}`\n"
                    f"- Snapshot: `{Path(str(alt.get('snapshot_path') or '')).name or 'none'}`\n"
                    f"- SHA-256 recorded at capture: `{stored or 'none recorded'}`\n"
                    f"- Clip: `{Path(str(alt.get('clip_path') or '')).name or 'none'}`")
        checked = st.session_state.setdefault("protect_hash_checks", {})
        if ok_snap and stored and st.button("Verify Snapshot Hash", key=f"vh_{aid}_{tab_key}"):
            checked[aid] = "matches the hash recorded at capture" if _sha256(snap_p) == stored.lower() else \
                "DOES NOT MATCH the hash recorded at capture"
        if aid in checked:
            st.caption(f"Snapshot integrity (checked now): {checked[aid]}.")
        elif not stored:
            st.caption("Integrity cannot be checked: no hash was recorded at capture.")


def _actions(alt, tab_key, ok_snap) -> None:
    aid = alt["alert_id"]
    who = C.operator_name()
    note = st.text_area("Note", key=f"note_{aid}_{tab_key}", height=68, placeholder="What you checked and why…")
    b = st.columns(6)
    if b[0].button("Acknowledge", key=f"ack_{aid}_{tab_key}", help="Take responsibility; cancels the escalation timer"):
        record_protect_acknowledgement(aid, operator_id=who, notes=note.strip() or "Manual operator acknowledgement")
        st.rerun()
    if b[1].button("Under Review", key=f"ur_{aid}_{tab_key}"):
        update_protect_alert_status(aid, "UNDER_REVIEW", notes=note.strip(), operator_id=who)
        st.rerun()
    if b[2].button("Resolve", key=f"res_{aid}_{tab_key}"):
        update_protect_alert_status(aid, "RESOLVED", notes=note.strip(), operator_id=who)
        st.rerun()
    if b[3].button("False Positive", key=f"fp_{aid}_{tab_key}"):
        update_protect_alert_status(aid, "FALSE_POSITIVE", notes=note.strip(), operator_id=who)
        st.rerun()
    if b[4].button("Escalate", key=f"esc_{aid}_{tab_key}", help="Mark for escalation (a local record; nothing is sent)"):
        update_protect_alert_status(aid, "ESCALATED", notes=note.strip(), operator_id=who)
        st.rerun()
    if b[5].button("Save Note", key=f"btn_note_{aid}_{tab_key}", disabled=False):
        if note.strip():
            update_protect_alert_status(aid, alt.get("status") or "NEW", notes=note.strip(), operator_id=who)
            st.rerun()
        else:
            st.warning("Type a note first.")

    from ui.state import active_investigation_id

    case = active_investigation_id()
    i1, i2 = st.columns([1, 2])
    if ok_snap and i1.button("Import to Case", key=f"imp_{aid}_{tab_key}", disabled=not case,
                             help=(f"Import this alert's snapshot, clip and record into investigation {case}" if case
                                   else "Select an investigation in Evidence upload first")):
        try:
            res = import_protect_alert_to_investigate(aid, case)
            st.success(res["message"])
        except Exception as e:
            st.error(str(e))
    if alt.get("investigation_id"):
        with i2:
            st.caption(f"Imported into investigation {alt['investigation_id']} (as a rule-based"
                       f"{' simulation' if C.is_sim_alert(alt) else ''} candidate).")
            st.page_link("ui/pages/repository.py", label="Open related evidence (case library)",
                         icon=":material/inventory_2:")
    elif not ok_snap:
        i2.caption("Nothing to import: this alert has no stored snapshot.")


def _emergency(alt, tab_key, sim) -> None:
    aid = alt["alert_id"]
    if alt.get("emergency_approval_status") == "APPROVED":
        st.success(f"Emergency escalation decision recorded by {alt.get('emergency_approved_by')} at "
                   f"{alt.get('emergency_approved_at')}: {alt.get('emergency_reason')}. A local record; nothing was sent.")
        return
    with st.expander("Record an emergency escalation decision (human only)", expanded=False):
        st.caption("Automatic dispatch does not exist. This records a person's decision after checking the evidence; "
                   "no message, call or dispatch is sent." + (" Simulation alert: the record is marked as a sandbox "
                                                              "test." if sim else ""))
        c1, c2 = st.columns(2)
        who = c1.text_input("Reviewer (self-declared)", value=C.operator_name(), key=f"op_{aid}_{tab_key}")
        why = c1.text_input("Reason after checking the evidence", value="", key=f"re_{aid}_{tab_key}",
                            placeholder="What you verified in the footage…")
        ok = c2.checkbox("I checked the snapshot/clip myself and decide to escalate (EOP-SEC-01).", key=f"chk_{aid}_{tab_key}")
        if c2.button("Record Escalation Decision", type="primary", key=f"btn_em_{aid}_{tab_key}"):
            if not ok or not why.strip():
                st.warning("Confirm the check and give a reason before recording the decision.")
            else:
                approve_emergency_escalation(alert_id=aid, operator_id=who,
                                             reason=f"{'[SIMULATION ESCALATION TEST] ' if sim else ''}{why.strip()}",
                                             is_simulation=sim)
                st.rerun()


def _incident_history(alt) -> None:
    aid = alt["alert_id"]
    with st.expander("Incident history", expanded=False):
        if alt.get("incident_id"):
            st.caption(f"Grouped in correlated incident {alt['incident_id']} (temporal co-occurrence, not proof of one "
                       "incident).")
        rows = [{"When (app clock)": r.get("created_at"), "Action": r.get("action_taken"), "By": r.get("performed_by"),
                 "Note / reason": r.get("reason_or_notes")} for r in get_protect_review_history(aid)]
        rows += [{"When (app clock)": a.get("created_at"), "Action": f"ACK record: {a.get('action_taken')}",
                  "By": a.get("user_name"), "Note / reason": a.get("notes")} for a in get_protect_acknowledgements(aid)]
        rows += [{"When (app clock)": e.get("escalated_at") or e.get("deadline_timestamp"),
                  "Action": f"Deadline {e.get('target_level')}: {e.get('status')}", "By": "system timer (local)",
                  "Note / reason": e.get("action_notes", "")} for e in get_protect_escalations(aid)]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No review action recorded yet.")


def _deadlines() -> None:
    st.caption("Response deadlines are checked whenever this page runs (there is no background service). Reaching a "
               "deadline writes a local record only.")
    esc = get_protect_escalations()
    if not esc:
        st.info("No response deadline in the queue. Deadlines are created for CRITICAL, HIGH and MEDIUM alerts.")
        return
    st.dataframe(pd.DataFrame([{
        "Escalation ID": e.get("escalation_id"), "Alert ID": e.get("alert_id"), "Target level": e.get("target_level"),
        "Deadline (app clock)": e.get("deadline_timestamp"), "Status": e.get("status"),
        "Reached at": e.get("escalated_at") or "pending",
    } for e in esc]), width="stretch", hide_index=True)


def _history() -> None:
    rev = get_protect_review_history()
    if not rev:
        st.info("No review action logged yet.")
        return
    st.dataframe(pd.DataFrame([{
        "Log ID": r.get("review_id"), "Alert ID": r.get("alert_id"), "Action": r.get("action_taken"),
        "Reviewer (self-declared)": r.get("performed_by"), "Note / reason": r.get("reason_or_notes"),
        "Logged at": r.get("created_at"),
    } for r in rev]), width="stretch", hide_index=True)
