"""Camera ground-plane calibration (investigator-entered) for 3D reconstruction.

The investigator marks at least four points on the floor in a camera frame and enters
their real floor positions in metres (e.g. tile corners, a measured doorway). A
homography H maps an image foot point (pixels) to floor coordinates (metres).

Positions obtained this way are ALGORITHMICALLY ESTIMATED: they assume the foot point
(bottom-centre of the detection box) touches a flat floor. Each projected point carries
an uncertainty radius = local scale of H (metres per pixel) x foot-point pixel
uncertainty, plus the calibration's own reprojection error.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from storage import db_manager

FOOT_PIXEL_SIGMA = 6.0   # typical bottom-edge jitter of a person box (pixels); stated in every estimate
METHODS = {
    "measured": "Floor points measured on site (tape / laser / plan)",
    "assumed_reference": "Floor points from ASSUMED dimensions of a reference object (scale not verified)",
}


def compute_homography(image_pts: Sequence[Sequence[float]], floor_pts: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """H (3x3) from >= 4 correspondences plus reprojection RMS in metres."""
    img = np.asarray(image_pts, dtype=np.float64)
    flr = np.asarray(floor_pts, dtype=np.float64)
    if img.shape != flr.shape or img.ndim != 2 or img.shape[1] != 2 or len(img) < 4:
        raise ValueError("Need at least 4 matching image (px) and floor (m) points.")
    if np.linalg.matrix_rank(np.c_[img, np.ones(len(img))]) < 3:
        raise ValueError("Image points are collinear; choose points spread over the floor.")
    H, _ = cv2.findHomography(img, flr, 0)
    if H is None:
        raise ValueError("Homography could not be computed from these points.")
    proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - flr) ** 2, axis=1))))
    return {"H": H.tolist(), "rms_m": rms}


def project(H: Sequence[Sequence[float]], px: float, py: float) -> Tuple[float, float]:
    p = cv2.perspectiveTransform(np.array([[[px, py]]], dtype=np.float64), np.asarray(H, dtype=np.float64))
    return float(p[0, 0, 0]), float(p[0, 0, 1])


def local_scale(H: Sequence[Sequence[float]], px: float, py: float, d: float = 1.0) -> float:
    """Metres per pixel around (px, py): mean displacement of a 1-pixel step in x and y."""
    x0, y0 = project(H, px, py)
    x1, y1 = project(H, px + d, py)
    x2, y2 = project(H, px, py + d)
    return float((np.hypot(x1 - x0, y1 - y0) + np.hypot(x2 - x0, y2 - y0)) / (2 * d))


def uncertainty_m(H: Sequence[Sequence[float]], px: float, py: float, rms_m: float = 0.0,
                  pixel_sigma: float = FOOT_PIXEL_SIGMA) -> float:
    return float(np.hypot(local_scale(H, px, py) * pixel_sigma, rms_m))


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def save_calibration(camera_id: str, image_pts: List[List[float]], floor_pts: List[List[float]],
                     image_size: Tuple[int, int], source_id: str = "", camera_position: Optional[Dict[str, Any]] = None,
                     notes: str = "", method: str = "measured") -> Dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    res = compute_homography(image_pts, floor_pts)
    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute("""
            INSERT INTO camera_calibration (camera_id, source_id, image_width, image_height, image_points_json,
                floor_points_json, homography_json, reprojection_rms_m, camera_position_json, method, notes,
                created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET source_id = excluded.source_id, image_width = excluded.image_width,
                image_height = excluded.image_height, image_points_json = excluded.image_points_json,
                floor_points_json = excluded.floor_points_json, homography_json = excluded.homography_json,
                reprojection_rms_m = excluded.reprojection_rms_m, camera_position_json = excluded.camera_position_json,
                method = excluded.method,
                notes = excluded.notes, updated_at = excluded.updated_at
        """, (camera_id, source_id, image_size[0], image_size[1], json.dumps(image_pts), json.dumps(floor_pts),
              json.dumps(res["H"]), res["rms_m"], json.dumps(camera_position) if camera_position else "", method, notes,
              now, now))
    db_manager.log_investigator_action("Camera calibrated", "Camera", camera_id,
                                       f"{method}: {len(image_pts)} floor points, reprojection RMS {res['rms_m']:.3f} m; {notes}")
    return res


def get_calibrations() -> Dict[str, Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM camera_calibration").fetchall()
    out = {}
    for r in rows:
        d = dict(r)
        d["H"] = json.loads(d["homography_json"])
        d["image_points"] = json.loads(d["image_points_json"])
        d["floor_points"] = json.loads(d["floor_points_json"])
        d["camera_position"] = json.loads(d["camera_position_json"]) if d.get("camera_position_json") else None
        out[d["camera_id"]] = d
    return out


def delete_calibration(camera_id: str) -> None:
    with db_manager.get_db_connection() as conn:
        conn.execute("DELETE FROM camera_calibration WHERE camera_id = ?", (camera_id,))
    db_manager.log_investigator_action("Camera calibration removed", "Camera", camera_id, "")
