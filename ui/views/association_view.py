"""Review queue for track-level cross-camera associations."""

import pandas as pd
import streamlit as st

from core.config import REVIEW_STATUSES
from services.correlation import track_association as TA
from services.evidence_graph.schema import short_track
from storage import db_manager
from ui import case_scope
from ui.state import active_investigation_id

BAND_ORDER = {"Strong candidate": 0, "Needs review": 1, "Timing conflict": 2}


def _crop(source_id: str, track_id: str, obs: pd.DataFrame):
    rows = obs[(obs["Source ID"] == source_id) & (obs["Track ID"] == track_id)]
    if rows.empty:
        return None
    best = rows.loc[pd.to_numeric(rows["Confidence"], errors="coerce").idxmax()]
    crop, _ = TA.full_crop(best["Evidence Path"] or "", best["Bounding Box"] or "")
    return None if crop is None else crop[:, :, ::-1]  # BGR -> RGB


def render_association_review(case_id: str):
    st.subheader("Cross-camera associations")
    st.caption(
        "Proposals pair tracks of the same class on different cameras using an OSNet re-identification embedding, "
        f"checked against each camera pair's transit window. Similarity >= {TA.STRONG_THRESHOLD:.2f} measured 92% "
        "precision on Market-1501; class or timing alone never creates a link. Every proposal needs your decision."
    )
    c1, c2 = st.columns([1, 3])
    if c1.button("Find associations", type="primary", key="btn_assoc_generate"):
        bar = st.progress(0.0)
        try:
            stats = TA.generate_associations(progress=lambda f, m: bar.progress(min(f, 1.0), text=m),
                                             investigation_id=case_id)
            st.toast(f"{stats['proposals']} proposal(s) from {stats['pairs']} candidate pair(s).")
        except FileNotFoundError as e:
            st.error(str(e))
        bar.empty()
    c2.caption("Set transit windows between cameras in Settings to turn timing into evidence. "
               "Re-running keeps your decisions.")

    df = case_scope.rows_within(TA.get_associations(), ["source_a", "source_b"], case_scope.source_ids(case_id))
    if df.empty:
        st.info("No proposals yet.")
        return
    f1, f2, f3 = st.columns(3)
    bands = f1.multiselect("Band", list(BAND_ORDER), default=list(BAND_ORDER), key="assoc_band")
    statuses = f2.multiselect("Review status", REVIEW_STATUSES, default=["Pending", "Flagged"], key="assoc_status")
    min_sim = f3.slider("Minimum similarity", 0.5, 1.0, TA.REVIEW_THRESHOLD, 0.01, key="assoc_min")
    view = df[df["band"].isin(bands) & df["review_status"].isin(statuses) & (df["appearance_similarity"] >= min_sim)]
    view = view.assign(_o=view["band"].map(BAND_ORDER)).sort_values(["_o", "appearance_similarity"], ascending=[True, False])
    counts = df["band"].value_counts().to_dict()
    st.caption(" · ".join(f"{k}: {counts.get(k, 0)}" for k in BAND_ORDER) + f" · showing {len(view)}")
    if view.empty:
        return
    labels = {r["association_id"]: f"{r['camera_a']} {short_track(r['track_a'])} ↔ {r['camera_b']} "
                                   f"{short_track(r['track_b'])} · {r['object_class']} · "
                                   f"{r['appearance_similarity']:.2f} · {r['band']}"
              for r in view.to_dict("records")}
    pick = st.selectbox("Proposal", list(labels), format_func=labels.get, key=f"assoc_pick_{case_id}")
    r = df[df["association_id"] == pick].iloc[0]
    obs = case_scope.observations(case_id, "CCTV")
    with st.container(border=True):
        a, mid, b = st.columns([1, 2, 1])
        for col, src, trk, cam in ((a, r["source_a"], r["track_a"], r["camera_a"]), (b, r["source_b"], r["track_b"], r["camera_b"])):
            with col:
                img = _crop(src, trk, obs)
                if img is not None:
                    st.image(img, caption=f"{cam} · {trk}", width="stretch")
                else:
                    st.caption(f"{cam} · {trk} (no crop on disk)")
        with mid:
            facts = {
                "Band": r["band"], "Appearance similarity": f"{r['appearance_similarity']:.3f}",
                "Colour similarity": "-" if pd.isna(r["colour_similarity"]) else f"{r['colour_similarity']:.3f}",
                "Timing": {"a_before_b": "left first → right later", "b_before_a": "right first → left later",
                           "overlaps": "simultaneous", "unknown": "not comparable"}.get(r["time_order"], r["time_order"]),
                "Gap": "-" if pd.isna(r["time_gap_seconds"]) else f"{r['time_gap_seconds']:.1f} s",
                "Transit window": {1: "satisfied", 0: "violated"}.get(None if pd.isna(r["transit_ok"]) else int(r["transit_ok"]), "unknown"),
                "Review": r["review_status"],
            }
            st.dataframe(pd.DataFrame(facts.items(), columns=["Evidence", "Value"]), hide_index=True, width="stretch")
            st.caption(r["reasoning"])
        with st.form(f"assoc_review_{pick}"):
            s1, s2 = st.columns([1, 3])
            status = s1.selectbox("Decision", REVIEW_STATUSES,
                                  index=REVIEW_STATUSES.index(r["review_status"]) if r["review_status"] in REVIEW_STATUSES else 0)
            notes = s2.text_input("Reason (recorded in the audit trail)", value=r["reviewer_notes"] or "")
            if st.form_submit_button("Save decision"):
                try:
                    TA.review_association(pick, status, notes, investigation_id=case_id)
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.toast(f"Saved: {status}")
                    st.rerun()


def render_transit_settings():
    st.subheader("Camera transit windows")
    st.caption(
        "How long it can take to walk or drive between two cameras. A hand-off outside this window is flagged as a "
        "timing conflict; inside it, timing supports the association. Mark cameras with overlapping views so "
        "simultaneous sightings are allowed. Without an entry, 0-120 s is assumed and labelled as a default."
    )
    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        return
    cams = case_scope.case_cameras(case_id)
    if len(cams) < 2:
        st.caption("Needs at least two CCTV cameras in the active investigation.")
        return
    current = case_scope.transitions(case_id)
    if not current.empty:
        st.dataframe(current.rename(columns={"camera_a": "Camera A", "camera_b": "Camera B", "min_seconds": "Min (s)",
                                             "max_seconds": "Max (s)", "overlapping_views": "Overlapping views",
                                             "notes": "Notes"}), hide_index=True, width="stretch")
    with st.form(f"transit_form_{case_id}"):
        c = st.columns([1, 1, 1, 1, 1])
        a = c[0].selectbox("Camera A", cams, key=f"transit_cam_a_{case_id}")
        b = c[1].selectbox("Camera B", cams, index=1, key=f"transit_cam_b_{case_id}")
        lo = c[2].number_input("Min (s)", 0.0, 86400.0, 0.0, 5.0, key=f"transit_min_{case_id}")
        hi = c[3].number_input("Max (s)", 0.0, 86400.0, 120.0, 5.0, key=f"transit_max_{case_id}")
        ov = c[4].checkbox("Overlapping views", key=f"transit_ov_{case_id}")
        notes = st.text_input("Notes", placeholder="e.g. corridor, about 40 m walk", key=f"transit_notes_{case_id}")
        if st.form_submit_button("Save window"):
            if a == b:
                st.error("Choose two different cameras.")
            else:
                try:
                    TA.save_transition(a, b, lo, hi, ov, notes, investigation_id=case_id)
                    st.toast(f"Saved {a} ↔ {b} for {case_id}.")
                    st.rerun()
                except (ValueError, RuntimeError) as e:
                    st.error(str(e))
