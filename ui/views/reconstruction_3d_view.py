"""Evidence-driven 3D reconstruction (spec -> Blender -> GLB -> forensic viewer).

Everything shown is built from stored evidence: tracked detections, the dense tracker run
that reproduces them, investigator calibrations and stored associations. Each element is
labelled OBSERVED / ESTIMATED / INFERRED / HYPOTHETICAL; the original recordings are never
modified (keyframes shown here are copies).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from services.reconstruction import blender_scene_compiler as BSC
from services.reconstruction import calibration as CAL
from services.reconstruction import reconstruction_registry as REG
from services.reconstruction import spec_compare as CMP
from services.reconstruction import scene_spec as SPEC
from services.reconstruction import trajectory as TRJ
from ui import case_scope

CATEGORY_HELP = {
    "OBSERVED": "the entity was detected in that camera at that moment (evidence marker = stored detection)",
    "ESTIMATED": "computed from a detection: floor position, tracked path, uncertainty disc, camera field of view",
    "INFERRED": "a reasoned link (possible same object on two cameras); the route between them is not drawn",
    "HYPOTHETICAL": "investigator narratives or illustrative presets, never evidence",
}


def _compiled_for_case(case_source_ids):
    """Compiled scenes built only from this investigation's recordings. Unattributable scenes are left out."""
    kept = []
    for entry in BSC.list_compiled():
        try:
            used = (BSC.load_spec(entry["recon_id"]).get("provenance") or {}).get("sources") or []
        except (OSError, ValueError):
            continue
        if used and set(used) <= case_source_ids:
            kept.append(entry)
    return kept


def _status_rows(sources, obs):
    cals = SPEC.usable_calibrations(sources)
    excluded = SPEC.calibration_exclusions(sources)
    rows = []
    for s in sources:
        o = obs[obs["Source ID"] == s["source_id"]] if not obs.empty else obs
        run = TRJ.latest_run(s["source_id"])
        cal = cals.get(s["camera_id"])
        rows.append({
            "Source": s["source_name"], "Camera": s["camera_id"], "Source ID": s["source_id"],
            "Detections": int(len(o)), "Tracks": int(o["Track ID"].nunique()) if len(o) else 0,
            "Dense trajectories": (f"{run['points']} pts, reproduces {run['evidence_match_rate']:.0%} of evidence"
                                   if run and run["evidence_match_rate"] is not None else ("yes" if run else "not run")),
            "Calibration": (f"{cal['method']} (RMS {cal['reprojection_rms_m']:.3f} m)" if cal else
                            f"not applied: {excluded[s['camera_id']]}" if s["camera_id"] in excluded else
                            "uncalibrated (schematic)"),
            "Start time": "verified" if s.get("recorded_start") else "not verified",
        })
    return pd.DataFrame(rows)


def _grid_keyframe(source_id: str, obs: pd.DataFrame):
    """Copy of the first stored keyframe with a 50-px grid, to read pixel coordinates."""
    if obs.empty:
        return None
    paths = [p for p in obs[obs["Source ID"] == source_id]["Evidence Path"].dropna().unique() if p]
    for p in paths:
        pp = Path(p)
        raw = pp.with_name(pp.stem + "_raw" + pp.suffix)
        img = cv2.imread(str(raw if raw.is_file() else pp))
        if img is None:
            continue
        h, w = img.shape[:2]
        for x in range(0, w, 50):
            cv2.line(img, (x, 0), (x, h), (0, 220, 255) if x % 100 == 0 else (0, 120, 140), 1)
            if x % 100 == 0:
                cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        for y in range(0, h, 50):
            cv2.line(img, (0, y), (w, y), (0, 220, 255) if y % 100 == 0 else (0, 120, 140), 1)
            if y % 100 == 0:
                cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None


def _calibration_panel(sources, case_id: str, obs: pd.DataFrame):
    st.caption("Mark at least four points on the floor in the camera image and enter their real floor positions "
               "in metres. Without calibration a camera is shown on a schematic floor: relative positions only, "
               "not metric.")
    cams = {f"{s['camera_id']} — {s['source_name']}": s for s in sources}
    if not cams:
        return
    pick = st.selectbox("Camera", list(cams), key=f"r3d_cal_cam_{case_id}")
    s = cams[pick]
    sid = s["source_id"]
    cal = SPEC.usable_calibrations([s]).get(s["camera_id"])
    # Calibrations are keyed by camera ID: never overwrite one that another investigation recorded.
    mismatch = SPEC.calibration_exclusions([s]).get(s["camera_id"])
    taken = cal is None and not mismatch and s["camera_id"] in CAL.get_calibrations()
    if taken:
        st.warning("This camera ID already has a calibration recorded for another investigation. "
                   "Rename the camera before calibrating it here.")
    elif mismatch:
        st.warning(f"The existing calibration is not applied: {mismatch}. Saving replaces it.")
    c1, c2 = st.columns([3, 2])
    with c1:
        img = _grid_keyframe(sid, obs)
        if img is not None:
            st.image(img, caption="Copy of a stored keyframe with a pixel grid (the original is not modified)",
                     width="stretch")
        else:
            st.info("No stored keyframe for this camera yet; run detection first.")
    with c2:
        default = pd.DataFrame(
            [{"px": p[0], "py": p[1], "X (m)": f[0], "Y (m)": f[1]} for p, f in zip(cal["image_points"], cal["floor_points"])]
            if cal else [{"px": None, "py": None, "X (m)": None, "Y (m)": None} for _ in range(4)])
        pts = st.data_editor(default, num_rows="dynamic", key=f"r3d_cal_pts_{s['camera_id']}", width="stretch")
        method = st.radio("Floor points are", list(CAL.METHODS), format_func=CAL.METHODS.get, key=f"r3d_cal_method_{sid}",
                          index=list(CAL.METHODS).index(cal["method"]) if cal and cal.get("method") in CAL.METHODS else 0)
        with st.expander("Camera position (optional, measured)"):
            pc = st.columns(3)
            pos = [pc[0].number_input("X m", value=0.0, key=f"r3d_cx_{sid}"),
                   pc[1].number_input("Y m", value=0.0, key=f"r3d_cy_{sid}"),
                   pc[2].number_input("Height m", value=0.0, key=f"r3d_cz_{sid}")]
            use_pos = st.checkbox("Use this measured position", value=False, key=f"r3d_cpos_{sid}")
        notes = st.text_input("Notes (how the points were measured)", key=f"r3d_cal_notes_{sid}")
        b1, b2 = st.columns(2)
        if b1.button("Save calibration", type="primary", key="r3d_cal_save", disabled=taken):
            good = pts.dropna()
            try:
                res = CAL.save_calibration(
                    s["camera_id"], good[["px", "py"]].astype(float).values.tolist(),
                    good[["X (m)", "Y (m)"]].astype(float).values.tolist(), (int(s.get("width") or 0), int(s.get("height") or 0)),
                    source_id=s["source_id"], camera_position={"position": pos} if use_pos else None, notes=notes, method=method)
                st.success(f"Saved. Reprojection RMS {res['rms_m']:.3f} m on {len(good)} points.")
            except ValueError as exc:
                st.error(str(exc))
        if cal and b2.button("Remove calibration", key="r3d_cal_del"):
            CAL.delete_calibration(s["camera_id"])
            st.rerun()
        if cal:
            st.caption(f"Current: {cal['method']}, RMS {cal['reprojection_rms_m']:.3f} m, updated {cal['updated_at']}")


def _render_reference(case_id: str, rid: str, spec, stats) -> None:
    """Durable reference of the selected scene (KI-14): stable ID, version, file check, history."""
    ver = REG.version_of(case_id, rid)
    if ver is None:
        c1, c2 = st.columns([3, 1])
        c1.caption(f"Content ID {rid} changes whenever the scene changes. This scene has no durable reference yet.")
        if c2.button("Record a durable reference", key=f"r3d_register_{case_id}"):
            try:
                ver = REG.record_version(case_id, spec, stats)
                st.toast(f"Recorded as {ver['stable_id']} version {ver['version']}.")
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))
        return
    check = REG.check_files(ver)
    versions = REG.history(case_id, ver["stable_id"])
    line = (f"Durable reference **{ver['stable_id']}** · version {ver['version']} of {len(versions)} · "
            f"content ID `{rid}` · file check: {check['message']}")
    (st.warning if check["status"] in ("CHANGED", "MISSING") else st.caption)(line)
    with st.expander(f"Versions of {ver['stable_id']}"):
        st.caption(REG.NOTE)
        st.dataframe(pd.DataFrame([{"Version": v["version"], "Content ID": v["content_id"], "Title": v["title"],
                                    "Quality": v["quality"], "Entities": v["entities"],
                                    "GLB SHA-256": (v.get("glb_sha256") or "")[:16], "Recorded": v["recorded_at"],
                                    "By": v["recorded_by"]} for v in versions]), hide_index=True, width="stretch")


def _render_comparison(case_id: str, rid: str, spec, labels) -> None:
    """R3D-INT: compare the selected scene (A) with another compiled scene of this case (B)."""
    others = {lbl: cid for lbl, cid in labels.items() if cid != rid}   # labels are already this case's scenes only
    with st.expander("Compare with another reconstruction of this case"):
        if not others:
            st.caption("Only one reconstruction is compiled for this case; build another (for example after a review "
                       "decision or a calibration) to compare them.")
            return
        st.caption(CMP.NOTE)
        pick = st.selectbox("Compare the selected scene (A) with (B)", list(others), key=f"r3d_cmp_pick_{case_id}")
        other_id = others[pick]
        try:
            other = BSC.load_spec(other_id)
        except (OSError, ValueError) as exc:
            st.error(f"Scene B could not be read: {exc}")
            return
        res = CMP.compare_specs(spec, other)
        n = res["entity_counts"]
        st.markdown(f"**Entities:** {n['same']} unchanged · {n['changed']} changed · {n['only in A']} only in A · "
                    f"{n['only in B']} only in B")
        header = pd.DataFrame(res["header"])
        header[["A", "B"]] = header[["A", "B"]].map(lambda v: "" if v is None else str(v))   # mixed types: text
        st.dataframe(header, hide_index=True, width="stretch")
        s = res["sources"]
        if s["only_in_a"] or s["only_in_b"]:
            st.caption(f"Recordings only in A: {', '.join(s['only_in_a']) or 'none'} · only in B: "
                       f"{', '.join(s['only_in_b']) or 'none'}")
        st.markdown("**Cameras**")
        st.dataframe(pd.DataFrame(res["cameras"]), hide_index=True, width="stretch")
        if res["trajectory_runs"]:
            st.markdown("**Dense tracker runs used**")
            st.dataframe(pd.DataFrame(res["trajectory_runs"]), hide_index=True, width="stretch")
        rows = res["entities"]
        if not st.checkbox("Show unchanged entities too", value=False, key=f"r3d_cmp_same_{case_id}"):
            rows = [r for r in rows if r["change"] != "same"]
        st.markdown("**Entities (camera-specific track IDs)**")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No entity differs.")
        o = res["scene_objects"]
        st.caption(f"Scene objects: {o['both']} in both · only in A: {', '.join(o['only_in_a']) or 'none'} · "
                   f"only in B: {', '.join(o['only_in_b']) or 'none'}")
        if res["links"]:
            st.markdown("**Cross-camera links (INFERRED)**")
            st.dataframe(pd.DataFrame(res["links"]), hide_index=True, width="stretch")
        if st.checkbox("Show both scenes side by side (loads both scene files)", value=False,
                       key=f"r3d_cmp_side_{case_id}"):
            from ui.components_3d.forensic_viewer import render_forensic_viewer

            ca, cb = st.columns(2)
            with ca:
                st.caption(f"A: {rid}")
                render_forensic_viewer(spec, BSC.get_compiled_scene_path(rid), height=420)
            with cb:
                st.caption(f"B: {other_id}")
                render_forensic_viewer(other, BSC.get_compiled_scene_path(other_id), height=420)


def render_evidence_reconstruction(case_id: str) -> None:
    st.markdown("Builds the scene **only from stored evidence**. Avatars appear only while a detection supports "
                "them, follow the tracked path, and disappear during gaps; nothing is animated across time that was "
                "not observed.")
    with st.expander("What the four categories mean"):
        for k, v in CATEGORY_HELP.items():
            st.markdown(f"- **{k}**: {v}")
        st.markdown("- Avatars are **neutral mannequins**: body shape, face, hair and clothing are not the person's. "
                    "Only standing and walking are depicted, from the measured floor speed.")

    sources = case_scope.sources(case_id, "CCTV")
    if not sources:
        st.info("No CCTV evidence registered in the selected investigation.")
        return
    obs = case_scope.observations(case_id, "CCTV")
    st.dataframe(_status_rows(sources, obs), hide_index=True, width="stretch")
    labels = {f"{s['camera_id']} — {s['source_name']} ({s['source_id']})": s["source_id"] for s in sources}
    with_obs = set(obs["Source ID"]) if not obs.empty else set()
    default = [k for k, v in labels.items() if v in with_obs][:4]
    chosen = st.multiselect("Recordings to reconstruct", list(labels), default=default, key=f"r3d_sources_{case_id}")
    ids = [labels[k] for k in chosen]

    with st.expander("Dense trajectories (re-run the tracker on every frame of the original recording)"):
        st.caption("Evidence records are stored once per sampled second. This re-runs the same detector and tracker "
                   "over the hash-verified recording and stores the box every few frames, so paths follow real frames "
                   "instead of straight lines between samples. A run is used only if it reproduces the stored "
                   f"evidence (≥ {TRJ.MIN_MATCH_RATE:.0%} of records: same track ID, IoU ≥ 0.5).")
        if st.button("Extract dense trajectories for selected recordings", key="r3d_trj", disabled=not ids):
            for sid in ids:
                bar = st.progress(0.0, text=f"Tracking {sid}")
                try:
                    r = TRJ.extract_trajectories(sid, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
                    msg = (f"{sid}: {r['points']} points from {r['frames']} frames in {r['elapsed_s']} s; evidence "
                           f"reproduced {r['evidence_matched']}/{r['evidence_checked']}")
                    (st.success if r["usable"] else st.warning)(msg + ("" if r["usable"] else " — NOT used (below threshold)"))
                except Exception as exc:
                    st.error(f"{sid}: {exc}")

    with st.expander("Camera calibration (ground plane)"):
        _calibration_panel([s for s in sources if s["source_id"] in ids] or sources, case_id, obs)

    c1, c2, c3 = st.columns([1, 2, 1])
    quality = c1.selectbox("Quality", list(SPEC.QUALITIES), index=1, key=f"r3d_quality_{case_id}",
                           help="draft: proxies only · standard: up to 6 rigged avatars, LOD body · high: up to 12, full mesh")
    title = case_scope.case_draft(c2.text_input, "Title", case_id, "r3d_title", initial="Incident reconstruction")
    stills = c3.checkbox("Render Blender stills", value=False, key=f"r3d_stills_{case_id}")
    if st.button("Build 3D reconstruction", type="primary", disabled=not ids, key="r3d_build"):
        if not BSC.blender_available():
            st.error(f"Blender not found at {BSC.BLENDER_EXE}.")
        else:
            spec = SPEC.build_spec(ids, quality=quality, title=title)
            sm = SPEC.summary(spec)
            if not spec["entities"]:
                st.warning("The selected recordings have no tracked detections to reconstruct.")
            else:
                still_req = []
                if stills:
                    t_mid = [e["samples"][len(e["samples"]) // 2]["t"] for e in spec["entities"][:3]]
                    still_req = [{"view": "Overview", "t": t} for t in t_mid] + \
                                [{"view": c["camera_id"], "t": t_mid[0]} for c in spec["cameras"][:2]]
                with st.spinner(f"Compiling in Blender ({sm['entities']} entities, {sm['rigged']} rigged)…"):
                    try:
                        res = BSC.compile_spec(spec, stills=still_req)
                        st.session_state[f"r3d_current_{case_id}"] = spec["recon_id"]
                        st.session_state[f"r3d_stills_out_{case_id}"] = res["stills"]
                        st.success(f"{spec['recon_id']}: compiled in {res['stats'].get('wall_s', 0)} s"
                                   + (" (cached)" if res["cached"] else ""))
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        try:
                            ver = REG.record_version(case_id, spec, res["stats"])
                            st.info(f"Durable reference **{ver['stable_id']}**, version {ver['version']}"
                                    + ("" if ver["new"] else " (already recorded)"))
                        except (OSError, ValueError) as exc:
                            st.warning(f"Compiled, but the durable reference was not recorded: {exc}")

    compiled = _compiled_for_case({s["source_id"] for s in case_scope.sources(case_id, include_test=True)})
    if not compiled:
        return
    recorded = REG.latest_by_content(case_id)

    def _scene_label(c):
        v = recorded.get(c["recon_id"])
        ref = f"{v['stable_id']} v{v['version']}" if v else "no durable reference"
        return f"{ref} — {c.get('title', '')} ({c.get('quality', '')}) · {c['recon_id']}"

    opts = {_scene_label(c): c["recon_id"] for c in compiled}
    cur = st.session_state.get(f"r3d_current_{case_id}")
    idx = next((i for i, v in enumerate(opts.values()) if v == cur), 0)
    rid = opts[st.selectbox("Reconstruction", list(opts), index=idx, key=f"r3d_pick_{case_id}")]
    spec = BSC.load_spec(rid)
    st_ = next(c for c in compiled if c["recon_id"] == rid)
    glb = BSC.get_compiled_scene_path(rid)
    m = st.columns(6)
    sm = SPEC.summary(spec)
    m[0].metric("Entities", sm["entities"])
    m[1].metric("Tracked samples", sm["samples"])
    m[2].metric("Evidence records", sm["evidence_samples"])
    m[3].metric("Gaps kept", sm["gaps"])
    m[4].metric("GLB", f"{glb.stat().st_size / 1e6:.1f} MB")
    m[5].metric("Compile", f"{st_.get('wall_s', st_.get('total_s', 0))} s")
    st.caption(f"Time basis: {spec['time_basis']} · {spec['environment']['note']}")
    _render_reference(case_id, rid, spec, st_)

    from ui.components_3d.forensic_viewer import render_forensic_viewer

    render_forensic_viewer(spec, glb, height=620)

    shots = [p for p in st.session_state.get(f"r3d_stills_out_{case_id}", []) if rid in p]
    if shots:
        st.markdown("**Blender renders of this reconstruction**")
        cols = st.columns(min(3, len(shots)))
        for i, pth in enumerate(shots):
            cols[i % len(cols)].image(pth, caption=Path(pth).name, width="stretch")
    with st.expander("Provenance and compile record"):
        st.json({"provenance": spec.get("provenance"), "compile": {k: v for k, v in st_.items() if k != "cache_key"}})
    _render_comparison(case_id, rid, spec, opts)
    d1, d2 = st.columns(2)
    d1.download_button("Download GLB", glb.read_bytes(), file_name=f"{rid}.glb", mime="model/gltf-binary", key="r3d_dl_glb")
    d2.download_button("Download reconstruction spec (JSON)", json.dumps(spec, indent=1, default=str),
                       file_name=f"{rid}.spec.json", mime="application/json", key="r3d_dl_spec")
