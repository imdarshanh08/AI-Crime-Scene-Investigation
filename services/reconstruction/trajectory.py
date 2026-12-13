"""Dense tracker trajectories for 3D reconstruction.

The detection pass stores one evidence record per sampled frame (default 1 s). For a 3D
reconstruction that is too coarse: a person can cross a room in a second. This module
re-runs the *same* detector and ByteTrack configuration over the original, hash-verified
recording and stores the tracker's box on every `frame_stride`-th frame.

Nothing is interpolated: each track point corresponds to a real decoded frame. Because
ByteTrack is run on every frame exactly as in the detection pass, track IDs reproduce the
stored evidence IDs; the run measures this (evidence_match_rate) by matching each stored
observation to the run's box on the same frame (same track ID and IoU >= 0.5). A run that
does not reproduce the evidence is reported, and the 3D spec falls back to evidence samples.
"""

from __future__ import annotations

import ast
import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from storage import db_manager

MAX_POINT_RATE_HZ = 10.0     # store at most ~10 positions per second per track
MIN_MATCH_RATE = 0.8         # below this the run is not used for the reconstruction


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_trajectories(source_id: str, conf_threshold: float = 0.35,
                         progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    """Dense tracker run over a registered recording, as a shared-GPU batch job."""
    from services import gpu_coordinator

    with gpu_coordinator.gpu_job("Dense trajectories"):
        return _extract_trajectories(source_id, conf_threshold, progress)


def _extract_trajectories(source_id: str, conf_threshold: float = 0.35,
                          progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    import torch

    from services.detection import yolo_detector as Y

    src = db_manager.get_source_by_id(source_id)
    if src is None or src["modality"] != "CCTV":
        raise ValueError("Not a CCTV source")
    from services.gatekeeper import authorize_operation

    decision = authorize_operation(source_id, "TRAJECTORY_EXTRACTION")   # case scope, lifecycle, file + SHA-256
    if not decision.allowed:
        raise PermissionError(f"Gatekeeper blocked TRAJECTORY_EXTRACTION: {decision.reason}")
    path = src["file_path"]
    sha = src.get("sha256_hash") or _sha256(path)

    t0 = time.perf_counter()
    device, _ = Y.get_optimal_device()
    model = Y.load_model(fresh=True)
    model_name = Path(Y._weights_path()).name
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps / MAX_POINT_RATE_HZ)))
    cam = src["camera_id"]

    # Evidence frames to reproduce: frame index -> list of (track_id, bbox)
    obs = db_manager.get_all_observations_df(modality="CCTV")
    ev: Dict[int, List] = {}
    if not obs.empty:
        for r in obs[obs["Source ID"] == source_id].to_dict("records"):
            try:
                b = [float(v) for v in ast.literal_eval(r["Bounding Box"])]
            except Exception:
                continue
            ev.setdefault(int(round(float(r["Timestamp (seconds)"]) * fps)), []).append((r["Track ID"], b))

    points, run_boxes, fi = [], {}, 0
    try:
        with torch.inference_mode():
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                res = model.track(source=frame, persist=True, tracker="bytetrack.yaml", device=device,
                                  imgsz=Y.inference_imgsz(device), conf=conf_threshold, verbose=False)[0]
                keep = fi % stride == 0
                if (keep or fi in ev) and res.boxes is not None:
                    for box in res.boxes:
                        if box.id is None:
                            continue
                        name = model.names[int(box.cls[0])]
                        tid = f"{cam}-T{int(box.id[0].item())}-{Y.class_slug(name)}"
                        xy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        if fi in ev:
                            run_boxes.setdefault(fi, []).append((tid, xy))
                        if keep:
                            points.append((fi, round(fi / fps, 3), tid, name, round(float(box.conf[0]), 3), *xy))
                fi += 1
                if progress and fi % 30 == 0 and total:
                    progress(min(fi / total, 1.0), f"Tracking frame {fi}/{total}")
    finally:
        cap.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    checked = matched = 0
    for f, items in ev.items():
        got = run_boxes.get(f, [])
        for tid, b in items:
            if tid in ("Untracked", ""):
                continue
            checked += 1
            if any(t == tid and _iou(b, gb) >= 0.5 for t, gb in got):
                matched += 1
    rate = matched / checked if checked else None
    run_id = "TRJ-" + hashlib.sha1(f"{source_id}{sha}{model_name}{conf_threshold}{stride}".encode()).hexdigest()[:10].upper()
    elapsed = time.perf_counter() - t0
    with db_manager.get_db_connection() as conn:
        conn.execute("DELETE FROM track_points WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM trajectory_runs WHERE run_id = ?", (run_id,))
        conn.executemany("INSERT INTO track_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         [(run_id, source_id, *p) for p in points])
        conn.execute("INSERT INTO trajectory_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (run_id, source_id, sha, model_name, "bytetrack.yaml", conf_threshold, fps, stride, fi,
                      len(points), rate, checked, round(elapsed, 2), db_manager._now()))
    db_manager.log_investigator_action(
        "Trajectory extraction", "EvidenceSource", source_id,
        f"{run_id}: {len(points)} track points from {fi} frames (every {stride}); evidence reproduced "
        f"{matched}/{checked}")
    return {"run_id": run_id, "points": len(points), "frames": fi, "stride": stride, "fps": fps,
            "evidence_checked": checked, "evidence_matched": matched, "evidence_match_rate": rate,
            "elapsed_s": round(elapsed, 2), "usable": rate is None or rate >= MIN_MATCH_RATE}


def latest_run(source_id: str) -> Optional[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        r = conn.execute("SELECT * FROM trajectory_runs WHERE source_id = ? ORDER BY created_at DESC LIMIT 1",
                         (source_id,)).fetchone()
    return dict(r) if r else None


def load_points(run_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """track_id -> ordered points."""
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM track_points WHERE run_id = ? ORDER BY track_id, frame_idx",
                            (run_id,)).fetchall()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["track_id"], []).append(dict(r))
    return out
