"""Evaluation and performance: measured results, ground-truth labelling and benchmark runs."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from core.config import ROOT
from evaluation import ground_truth as GT
from evaluation import metrics as M
from evaluation.results import latest, list_results
from services.correlation import track_association as TA
from services.evidence_graph.visualization import get_detection_crop_data_uri
from storage import db_manager
from ui.components import page_header

# Validated categorical slots for the dark chart surface (dataviz palette, dark steps).
SERIES_1, SERIES_2 = "#3987e5", "#d95926"
TEXT, MUTED, GRID = "#e2e8f0", "#8a99b0", "#1f2c42"


def _pct(v):
    return M.fmt(v, pct=True)


def _provenance(rec):
    env = rec.get("environment", {})
    st.caption(
        f"Measured {rec['measured_at']} · dataset: {rec['dataset'].get('name')} · method: {rec['method']} · "
        f"{env.get('gpu') or 'CPU'} · code {env.get('git_commit') or '?'}"
    )
    if rec.get("notes"):
        st.caption(rec["notes"])


def _style(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID)
            .configure_legend(labelColor=TEXT, titleColor=MUTED)
            .configure(background="transparent"))


def _not_measured(what: str, how: str):
    st.info(f"Not yet measured: {what}. {how}")


# ---------------------------------------------------------------------------
def _detection():
    rec = latest("detection")
    if not rec:
        return _not_measured("object detection", "Run the detection benchmark in the 'Run benchmarks' tab.")
    m = rec["metrics"]
    c = st.columns(5)
    c[0].metric("Precision", _pct(m["precision"]))
    c[1].metric("Recall", _pct(m["recall"]))
    c[2].metric("F1", _pct(m["f1"]))
    c[3].metric("mAP@0.5", _pct(m["mAP50"]))
    c[4].metric("mAP@0.5:0.95", _pct(m["mAP50_95"]))
    rows = [{"Class": k, "Precision": v["precision"], "Recall": v["recall"], "AP50": v["AP50"], "AP50-95": v["AP50_95"]}
            for k, v in m["focus_classes"].items()]
    if rows:
        st.markdown("**Classes used by this application**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                    ("Precision", "Recall", "AP50", "AP50-95")})
    st.caption(f"Inference {m['speed_ms_per_image']['inference']} ms/image, peak GPU memory "
               f"{m['peak_gpu_memory_mb']} MB (PyTorch allocations).")
    _provenance(rec)


def _reid():
    rec = latest("reid")
    if not rec:
        return _not_measured("cross-camera appearance matching",
                             "Download Market-1501 and run the re-ID benchmark (see 'Run benchmarks').")
    summary = rec["metrics"]["summary"]
    labels = {"colour_histogram": "Colour histogram (previous)", "mobilenet_v3_large": "MobileNetV3 (ImageNet)",
              "resnet50": "ResNet-50 (ImageNet)", "osnet": "OSNet re-ID (MSMT17)"}
    df = pd.DataFrame([{"Method": labels.get(k, k), "Rank-1": v["rank1"], "Rank-5": v["rank5"], "Rank-10": v["rank10"],
                        "mAP": v["mAP"], "Pair AP": v["pair_AP"], "Best F1": v["best_f1"],
                        "F1 threshold": v["best_f1_threshold"]} for k, v in summary.items()])
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("**Rank-1 accuracy by method**")
        bars = alt.Chart(df).mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=22).encode(
            x=alt.X("Rank-1:Q", axis=alt.Axis(format="%", grid=True), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Method:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("Method:N"), alt.Tooltip("Rank-1:Q", format=".1%"), alt.Tooltip("mAP:Q", format=".1%")],
        )
        text = bars.mark_text(align="left", dx=4, color=TEXT).encode(text=alt.Text("Rank-1:Q", format=".1%"))
        st.altair_chart(_style((bars + text).properties(height=190)), width="stretch")
    with right:
        st.markdown("**Precision vs recall for same-person decisions**")
        rows = []
        for key, name in (("osnet", "OSNet re-ID"), ("colour_histogram", "Colour histogram")):
            for r in rec["metrics"]["methods"][key]["verification"]["sweep"]:
                if r["precision"] is not None and r["recall"] is not None:
                    rows.append({"Method": name, "Recall": r["recall"], "Precision": r["precision"],
                                 "Threshold": r["threshold"]})
        pr = pd.DataFrame(rows)
        colour = alt.Color("Method:N", scale=alt.Scale(domain=["OSNet re-ID", "Colour histogram"],
                                                       range=[SERIES_1, SERIES_2]), legend=alt.Legend(orient="top"))
        line = alt.Chart(pr).mark_line(strokeWidth=2).encode(
            x=alt.X("Recall:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Precision:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])), color=colour)
        pts = alt.Chart(pr).mark_point(size=70, filled=True).encode(
            x="Recall:Q", y="Precision:Q", color=colour,
            tooltip=["Method:N", alt.Tooltip("Threshold:Q", format=".2f"), alt.Tooltip("Precision:Q", format=".1%"),
                     alt.Tooltip("Recall:Q", format=".1%")])
        st.altair_chart(_style((line + pts).properties(height=190)), width="stretch")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                ("Rank-1", "Rank-5", "Rank-10", "mAP", "Pair AP", "Best F1")})
    v = rec["metrics"]["methods"]["osnet"]["verification"]
    chosen = next((r for r in v["sweep"] if abs(r["threshold"] - TA.STRONG_THRESHOLD) < 1e-6), None)
    if chosen:
        st.caption(f"The application's 'strong candidate' threshold ({TA.STRONG_THRESHOLD:.2f}) gave precision "
                   f"{_pct(chosen['precision'])}, recall {_pct(chosen['recall'])} and false-match rate "
                   f"{_pct(chosen['false_match_rate'])} on {v['positive_pairs']:,} same-person and "
                   f"{v['negative_pairs']:,} different-person cross-camera pairs.")
    _provenance(rec)


def _performance():
    rec = latest("performance")
    if not rec:
        return _not_measured("processing speed", "Run the performance benchmark in 'Run benchmarks'.")
    m = rec["metrics"]
    c = st.columns(4)
    c[0].metric("Throughput", f"{m['overall_processing_fps']} fps")
    c[1].metric("Frames processed", f"{m['total_frames']:,}")
    c[2].metric("Peak GPU memory", f"{m['max_peak_gpu_memory_mb']} MB", help="PyTorch allocations; excludes the CUDA context.")
    c[3].metric("Peak process RAM", f"{m['max_peak_process_ram_mb']:.0f} MB")
    df = pd.DataFrame([{"Camera": k, **v} for k, v in m["per_video"].items()])
    st.markdown("**Real-time factor per recording** (2.0 = processes 2 s of video per second)")
    bars = alt.Chart(df).mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=22).encode(
        x=alt.X("realtime_factor:Q", title="× real time"), y=alt.Y("Camera:N", title=None),
        tooltip=["Camera", "resolution", alt.Tooltip("processing_fps:Q", title="fps"),
                 alt.Tooltip("realtime_factor:Q", title="× real time"), "frames"])
    text = bars.mark_text(align="left", dx=4, color=TEXT).encode(text=alt.Text("realtime_factor:Q", format=".2f"))
    st.altair_chart(_style((bars + text).properties(height=170)), width="stretch")
    st.dataframe(df, hide_index=True, width="stretch")
    _provenance(rec)


def _scenario():
    rec = latest("scenario")
    if not rec:
        return _not_measured("end-to-end accuracy on your own footage",
                             "Label tracks in the 'Ground truth' tab, then run the scenario evaluation.")
    m = rec["metrics"]
    st.markdown(f"**{m['labelled_tracks']} of {m['total_tracks']} tracks labelled · "
                f"{len(m['identities'])} identities**")
    t = m["tracking"]
    c = st.columns(4)
    c[0].metric("False-track rate", _pct(t["false_track_rate"]))
    c[1].metric("Fragmentations", t["fragmentations"], help="Extra track IDs for one appearance (ID-switch proxy).")
    c[2].metric("Appearance recall", _pct(t["appearance_recall"]))
    c[3].metric("Provenance completeness", _pct(m["graph"]["provenance_completeness"]))
    st.markdown("**Cross-camera association vs baselines**")
    names = {"time_class": "Time + class only (previous)", "colour": "Colour histogram",
             "reid_any": "OSNet (strong + review)", "reid_strong": "OSNet (strong only)"}
    st.dataframe(pd.DataFrame([{"Method": names[k], "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1"],
                                "False associations": v["fp"], "Missed": v["fn"]}
                               for k, v in m["association"]["methods"].items()]),
                 hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Precision", "Recall", "F1")})
    g, r = m["graph"], m["reconstruction"]
    rows = [
        ("Identity-link precision (graph)", _pct(g["identity_links"]["precision"])),
        ("Identity-link recall (graph)", _pct(g["identity_links"]["recall"])),
        ("Temporal direction accuracy", _pct(g["temporal_direction_accuracy"])),
        ("Retrieval precision (mean per identity)", _pct(r["mean_retrieval_precision"])),
        ("Retrieval recall (mean per identity)", _pct(r["mean_retrieval_recall"])),
        ("Appearance order (Kendall tau)", M.fmt(r["order_kendall_tau_mean"], pct=False)),
        ("Mean timestamp deviation", "n/a" if r["timestamp_deviation"]["mean_abs_s"] is None
         else f"{r['timestamp_deviation']['mean_abs_s']:.2f} s"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Metric", "Value"]), hide_index=True, width="stretch")
    _provenance(rec)


# ---------------------------------------------------------------------------
def _ground_truth():
    st.markdown(
        "Label what each track really shows. Use the same name for the same real object in every camera "
        "(e.g. `red backpack`, `man in grey hoodie`). Tick **Not a real target** for false detections. "
        "Labels are used only for evaluation, never by the analysis."
    )
    tracks = TA.tracks_table()
    if tracks.empty:
        st.info("No tracks yet. Run CCTV analysis first.")
        return
    labels = GT.get_track_labels()
    obs = db_manager.get_all_observations_df(modality="CCTV").set_index("Observation ID")
    rows = []
    for r in tracks.sort_values(["camera_id", "t_start"]).to_dict("records"):
        best = obs.loc[r["best_obs"]] if r["best_obs"] in obs.index else None
        thumb = get_detection_crop_data_uri(best["Evidence Path"], best["Bounding Box"]) if best is not None else ""
        lab = labels.get((r["source_id"], r["track_id"]), "__unlabelled__")
        rows.append({"Crop": thumb, "Camera": r["camera_id"], "Class": r["object_class"],
                     "Track": r["track_id"], "From (s)": round(r["t_start"], 1), "To (s)": round(r["t_end"], 1),
                     "Sightings": r["n_obs"], "Identity": "" if lab in (None, "__unlabelled__") else lab,
                     "Not a real target": lab is None, "_src": r["source_id"]})
    df = pd.DataFrame(rows)
    f1, f2 = st.columns(2)
    cams = f1.multiselect("Cameras", sorted(df["Camera"].unique()), key="gt_cams", placeholder="All")
    classes = f2.multiselect("Classes", sorted(df["Class"].unique()), key="gt_classes", placeholder="All")
    view = df
    if cams:
        view = view[view["Camera"].isin(cams)]
    if classes:
        view = view[view["Class"].isin(classes)]
    edited = st.data_editor(
        view, hide_index=True, width="stretch", key="gt_editor", height=480,
        disabled=["Crop", "Camera", "Class", "Track", "From (s)", "To (s)", "Sightings"],
        column_config={"Crop": st.column_config.ImageColumn("Crop", width="small"), "_src": None,
                       "Identity": st.column_config.TextColumn("Identity", help="Same name = same real object")},
    )
    done = sum(1 for k in labels)
    st.caption(f"{done} of {len(df)} tracks labelled.")
    if st.button("Save labels", type="primary", key="gt_save"):
        changed = 0
        for r in edited.to_dict("records"):
            key = (r["_src"], r["Track"])
            ident = (r["Identity"] or "").strip()
            if r["Not a real target"]:
                if labels.get(key, "__x__") is not None:
                    GT.save_track_label(*key, None)
                    changed += 1
            elif ident:
                if labels.get(key) != ident:
                    GT.save_track_label(*key, ident)
                    changed += 1
            elif key in labels:
                GT.clear_track_label(*key)
                changed += 1
        if changed:
            db_manager.log_investigator_action("Ground-truth track labels saved", "Evaluation", "gt_track_labels",
                                               f"{changed} change(s)")
        st.toast(f"Saved {changed} change(s).")
        st.rerun()

    st.divider()
    st.markdown("**When each object is actually visible** (seconds from the start of that camera's recording). "
                "Include appearances the system missed: they count against recall.")
    app = GT.get_appearances()
    if app.empty:
        app = pd.DataFrame(columns=["gt_identity", "camera_id", "t_start", "t_end", "notes"])
    cams_all = sorted(df["Camera"].unique())
    edited_app = st.data_editor(
        app, num_rows="dynamic", hide_index=True, width="stretch", key="gt_app_editor",
        column_config={"gt_identity": st.column_config.TextColumn("Identity"),
                       "camera_id": st.column_config.SelectboxColumn("Camera", options=cams_all),
                       "t_start": st.column_config.NumberColumn("Visible from (s)", min_value=0.0, format="%.1f"),
                       "t_end": st.column_config.NumberColumn("Visible until (s)", min_value=0.0, format="%.1f"),
                       "notes": st.column_config.TextColumn("Notes")},
    )
    if st.button("Save appearances", key="gt_app_save"):
        n = GT.save_appearances(edited_app)
        st.toast(f"Saved {n} appearance(s).")
        st.rerun()


VARIANT_LABELS = {
    "original": "Original (untampered)", "reencode": "Re-encoded only (untampered)",
    "delete_reencoded": "1.5 s deleted, re-encoded", "delete_timestamp_gap": "1.5 s deleted, timestamps kept",
    "insert_foreign": "2 s of other footage inserted", "duplicate_sequence": "1.5 s copied from earlier",
    "freeze": "2 s frozen frame", "audio_dropout": "0.5 s audio muted",
}


def _forensics():
    rec = latest("forensics")
    if not rec:
        _not_measured("forensic tampering detection", "Run the controlled-tampering validation in 'Run benchmarks'.")
    else:
        m = rec["metrics"]
        c = st.columns(3)
        c[0].metric("False-alarm rate", _pct(m["false_positive_rate"]),
                    help="Untampered files (original + plain re-encode) assessed as potential tampering or worse.")
        c[1].metric("Detection rate", _pct(m["detection_rate"]), help="Manipulated files flagged.")
        c[2].metric("Localisation rate", _pct(m["localisation_rate"]),
                    help="Manipulated files with a moderate/strong finding within 1 s of the true edit time.")
        rows = []
        for k, b in m["by_variant"].items():
            rows.append({"Manipulation": VARIANT_LABELS.get(k, k), "Should be flagged": "no" if "negative" in b["kind"] else "yes",
                         "Files": b["n"], "Flagged": b["flagged"], "Flag rate": b["rate"], "High concern": b["high"],
                         "Localised": b["localised"]})
        df = pd.DataFrame(rows)
        st.markdown("**Result per manipulation type**")
        bars = alt.Chart(df).mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=18).encode(
            x=alt.X("Flag rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Manipulation:N", sort=None, title=None),
            tooltip=["Manipulation", "Files", "Flagged", alt.Tooltip("Flag rate:Q", format=".0%"), "Localised"])
        text = bars.mark_text(align="left", dx=4, color=TEXT).encode(text=alt.Text("Flag rate:Q", format=".0%"))
        st.altair_chart(_style((bars + text).properties(height=240)), width="stretch")
        st.caption("For the two untampered rows a low flag rate is correct (false alarms); for the others a high rate "
                   "is correct (detections).")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Flag rate": st.column_config.NumberColumn(format="%.2f")})
        with st.expander("Every file examined"):
            st.dataframe(pd.DataFrame(m["rows"]), hide_index=True, width="stretch")
        _provenance(rec)
    st.divider()
    rec = latest("audio_events")
    if not rec:
        _not_measured("sound-event detection", "Run the ESC-50 glass-breaking benchmark in 'Run benchmarks'.")
        return
    m = rec["metrics"]
    a = m["at_app_threshold"]
    st.markdown("**Glass-breaking detection (PANNs CNN14) on ESC-50**")
    c = st.columns(4)
    c[0].metric("Average precision", _pct(m["average_precision"]))
    c[1].metric("Precision at app threshold", _pct(a["precision"]))
    c[2].metric("Recall at app threshold", _pct(a["recall"]))
    c[3].metric("False alarms", f"{a['fp']} of {m['negatives']}")
    st.caption(f"{m['positives']} glass-breaking clips vs {m['negatives']} clips of other sounds (incl. knocks, claps, "
               f"footsteps). Threshold {a['threshold']}. Gunshot-like detection is not measured (no labelled data).")
    _provenance(rec)


def _run():
    st.markdown("Every run is saved with its dataset, hardware and code version; earlier runs are kept for comparison.")
    market = (ROOT / "datasets" / "Market-1501-v15.09.15" / "query").exists()
    osnet = (ROOT / "models" / "osnet_x1_0_msmt17.pth").is_file()
    rows = [
        ("Object detection (COCO128, 128 labelled images)", "evaluation.bench_detection", "about 20 s", True),
        ("Processing performance (case recordings)", "evaluation.bench_performance", "about 1 min", True),
        ("Cross-camera appearance matching (Market-1501)", "evaluation.bench_reid", "about 4 min",
         market and osnet),
        ("End-to-end accuracy on labelled case footage", "evaluation.scenario", "seconds", bool(GT.get_track_labels())),
        ("Forensic tampering detection (controlled manipulations of case videos)", "evaluation.tamper_lab",
         "about 5 min", True),
        ("Sound-event detection (ESC-50 glass breaking)", "evaluation.bench_audio_events", "about 1 min",
         (ROOT / "models" / "Cnn14_mAP0.431.pth").is_file()),
    ]
    for title, module, dur, ready in rows:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{title}** · {dur}")
        c1.caption(f"Command line: `python -m {module}`")
        if c2.button("Run", key=f"run_{module}", disabled=not ready, width="stretch"):
            with st.spinner(f"Running {title}..."):
                try:
                    mod = __import__(module, fromlist=["run"])
                    out = mod.run()
                    if isinstance(out, dict) and out.get("status") == "not evaluated":
                        st.warning(out["reason"])
                    else:
                        st.success("Done. Results are shown in the tabs above.")
                except SystemExit as e:
                    st.error(str(e))
                except Exception as e:  # report, don't crash the page
                    st.error(f"Benchmark failed: {e}")
    if not (market and osnet):
        st.caption("Re-ID benchmark assets: `python -m evaluation.download osnet market` (164 MB, checksum-verified).")
    history = list_results()
    if history:
        st.markdown("**Run history**")
        st.dataframe(pd.DataFrame([{"Suite": r.get("suite"), "Measured": r.get("measured_at"),
                                    "Dataset": (r.get("dataset") or {}).get("name"), "File": Path(r["_file"]).name}
                                   for r in reversed(history)]), hide_index=True, width="stretch")


def render():
    page_header(
        "Evaluation and performance",
        "Measured results only. Each figure states its dataset, date, hardware and code version; anything not yet "
        "measured is shown as such.",
        eyebrow="Quality",
    )
    tabs = st.tabs(["Digital forensics", "Your footage", "Cross-camera matching", "Detection", "Performance",
                    "Ground truth", "Run benchmarks"])
    with tabs[0]:
        _forensics()
    with tabs[1]:
        _scenario()
    with tabs[2]:
        _reid()
    with tabs[3]:
        _detection()
    with tabs[4]:
        _performance()
    with tabs[5]:
        _ground_truth()
    with tabs[6]:
        _run()


if __name__ == "__main__":
    render()
