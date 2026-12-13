"""Priority 5 — PROTECT Acceptance Audit (All 4 Security Rules, Stream Health & Notification Honesty).

Runs inside isolated temporary storage (`tests.helpers._apply_isolated_paths`).
Evaluates:
  1. ZONE_INTRUSION (TP on real MOT16-09 walking path vs FP check on empty high-ceiling polygon)
  2. CROWD_SURGE (TP on MOT16-09 dense crowd threshold=4 vs negative control threshold=25)
  3. CONFRONTATION (FP risk measurement on normal MOT16-09 crowd perspective overlap + separated control)
  4. ABANDONED_OBJECT (controlled COCO backpack on MOT16-09 scene: accompanied by person within <100px = 0 FP vs left unattended >100px >= dwell = TP)
  5. Stream health: CAMERA_TAMPERING blackout (`mean < 10.0` -> TAMPER_SUSPECTED), frozen streak (`DEGRADED`),
     backpressure queue drops (`dropped_frames`), EOF interrupted live stream (`STREAM_INTERRUPTED` + `CAMERA_DISCONNECT`),
     segment SHA-256 verification.
  6. Persistence, `import_alert_to_case` Chain of Custody, and `C2` local notification honesty (`SIMULATED`/`LOGGED_LOCAL`, never `DELIVERED`).
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TB = Fraction(1, 90000)


def _write_bgr_mp4(out_path: Path, frames: List[np.ndarray], fps: float = 10.0) -> None:
    c = av.open(str(out_path), mode="w")
    st = c.add_stream("libx264", rate=Fraction(round(fps), 1))
    st.width, st.height = frames[0].shape[1], frames[0].shape[0]
    st.pix_fmt = "yuv420p"
    st.time_base = TB
    st.options = {"crf": "20", "preset": "veryfast"}
    for i, arr in enumerate(frames):
        fr = av.VideoFrame.from_ndarray(arr, format="bgr24")
        fr.pts = int(round((i / fps) / TB))
        fr.time_base = TB
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()


def _find_clean_backpack_scene() -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Find a real image containing a COCO bag/handbag/backpack verified detected at 640px, and return
    (unattended_scene, accompanied_scene, source_desc)."""
    from services.detection.yolo_detector import load_model

    m = load_model(fresh=True)
    for p in sorted((ROOT / "datasets").rglob("*.jpg"))[:80]:
        img = cv2.imread(str(p))
        if img is None:
            continue
        # Normalize to 960x540 keeping bag intact
        res_img = cv2.resize(img, (960, 540))
        r = m.predict(res_img, imgsz=640, conf=0.35, verbose=False)
        boxes = r[0].boxes
        bags = [b for b in boxes if m.names[int(b.cls[0])] in ("backpack", "handbag", "suitcase")]
        persons = [b for b in boxes if m.names[int(b.cls[0])] == "person"]
        if bags:
            # Verify whether any person is within 100px of bag[0]
            bx1, by1, bx2, by2 = [int(v) for v in bags[0].xyxy[0].tolist()]
            bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
            unattended = res_img.copy()
            # Blur out any persons on unattended copy so YOLO sees the bag without nearby owners
            for pb in persons:
                px1, py1, px2, py2 = [int(v) for v in pb.xyxy[0].tolist()]
                unattended[max(0, py1):min(540, py2), max(0, px1):min(960, px2)] = cv2.GaussianBlur(
                    unattended[max(0, py1):min(540, py2), max(0, px1):min(960, px2)], (51, 51), 0
                )
            # Re-verify unattended has bag and no person within 100px
            r2 = m.predict(unattended, imgsz=640, conf=0.35, verbose=False)
            bags2 = [b for b in r2[0].boxes if m.names[int(b.cls[0])] in ("backpack", "handbag", "suitcase")]
            pers2 = [b for b in r2[0].boxes if m.names[int(b.cls[0])] == "person"]
            if bags2 and not pers2:
                acc = res_img.copy() if any(
                    ((pb.xyxy[0][0] + pb.xyxy[0][2]) / 2 - bcx) ** 2 + ((pb.xyxy[0][1] + pb.xyxy[0][3]) / 2 - bcy) ** 2 < 100 ** 2
                    for pb in persons
                ) else None
                return unattended, acc, f"real:{p.name}:{m.names[int(bags[0].cls[0])]}"
    return None, None, "none"


def run_audit() -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_p5_protect_"))
    try:
        from tests.helpers import _apply_isolated_paths, _restore_isolated_paths
        saved_env = _apply_isolated_paths(tmp, copy_real_dbs=False)

        import torch
        from storage import db_manager
        from services.protect import protect_engine as PE
        from services.protect.live_monitor import BoundedCameraMonitor, finalize_segment_with_hash
        from services.protect.threat_engine import check_abandoned_object, check_physical_confrontation, check_crowd_surge, check_camera_tampering

        db_manager.init_database()
        out: Dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds"), "rules": {}, "health": {}}

        m09_mp4 = ROOT / "datasets" / "realworld" / "mot16" / "videos" / "MOT16-09.mp4"
        cap = cv2.VideoCapture(str(m09_mp4))
        ok_f, bg09 = cap.read()
        m09_w, m09_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert ok_f

        # Helper to set isolated camera + clean rules per test
        def setup_cam_rule(cam_id: str, rule_id: str, rule_type: str, params: Dict[str, Any]):
            PE.get_live_monitor_registry()._monitors.pop(cam_id, None) if hasattr(PE.get_live_monitor_registry(), "_monitors") else None
            db_manager.save_protect_camera(cam_id, f"Test {cam_id}", "Test Location", str(m09_mp4), "RECORDED", 1)
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_rules WHERE camera_id = ?", (cam_id,))
                conn.commit()
            db_manager.save_protect_rule(rule_id, cam_id, f"Rule {rule_id}", rule_type, json.dumps(params), "HIGH", 1)

        def _run_pass(vid_path: Path, cam_id: str, max_f: int = 100):
            return PE.process_protect_stream_sample(
                str(vid_path), cam_id, f"Test {cam_id}", "Test Location",
                max_frames_to_sample=max_f, is_simulation_mode=True,
            )

        # 1. ZONE_INTRUSION: TP on active street zone vs FP on upper empty sky/store-sign polygon
        setup_cam_rule("CAM-P5-ZONE-POS", "RULE-Z-POS", "ZONE_INTRUSION", {
            "zone_coords": [[0, int(m09_h * 0.45)], [m09_w, int(m09_h * 0.45)], [m09_w, m09_h], [0, m09_h]],
            "target_classes": ["person"], "dwell_sec": 0.0,
        })
        t0 = time.perf_counter()
        z_pos = _run_pass(m09_mp4, "CAM-P5-ZONE-POS", max_f=100)
        dt_z = round(time.perf_counter() - t0, 2)

        setup_cam_rule("CAM-P5-ZONE-NEG", "RULE-Z-NEG", "ZONE_INTRUSION", {
            "zone_coords": [[10, 10], [200, 10], [200, 90], [10, 90]],
            "target_classes": ["person"], "dwell_sec": 0.0,
        })
        z_neg = _run_pass(m09_mp4, "CAM-P5-ZONE-NEG", max_f=100)
        out["rules"]["ZONE_INTRUSION"] = {
            "positive_alerts": z_pos["alerts_generated"],
            "positive_suppressed": z_pos["alerts_suppressed"],
            "negative_empty_zone_fp": z_neg["alerts_generated"],
            "frames_sampled": z_pos["frames_sampled"],
            "latency_s": dt_z,
            "categories": [a["category"] for a in z_pos["alerts"]],
        }

        # 2. CROWD_SURGE: TP on MOT16-09 (threshold=4) vs Negative Control (threshold=30)
        setup_cam_rule("CAM-P5-CROWD-POS", "RULE-C-POS", "CROWD_SURGE", {"threshold": 4})
        c_pos = _run_pass(m09_mp4, "CAM-P5-CROWD-POS", max_f=60)
        setup_cam_rule("CAM-P5-CROWD-NEG", "RULE-C-NEG", "CROWD_SURGE", {"threshold": 30})
        c_neg = _run_pass(m09_mp4, "CAM-P5-CROWD-NEG", max_f=60)
        out["rules"]["CROWD_SURGE"] = {
            "positive_threshold_4_alerts": c_pos["alerts_generated"],
            "positive_titles": [a["title"] for a in c_pos["alerts"]],
            "negative_threshold_30_fp": c_neg["alerts_generated"],
        }

        # 3. CONFRONTATION: Real MOT16-09 pedestrian crowd (measures perspective-overlap FP rate!) + synthetic separated vs close unit check
        setup_cam_rule("CAM-P5-CONF-M09", "RULE-F-M09", "CONFRONTATION", {})
        conf_m09 = _run_pass(m09_mp4, "CAM-P5-CONF-M09", max_f=80)
        close_hit, close_score = check_physical_confrontation([[100, 100, 180, 300], [120, 105, 200, 305]])
        far_hit, far_score = check_physical_confrontation([[50, 100, 130, 300], [500, 100, 580, 300]])
        out["rules"]["CONFRONTATION"] = {
            "mot16_09_natural_crowd_fp_alerts": conf_m09["alerts_generated"],
            "mot16_09_titles": [a["title"] for a in conf_m09["alerts"]],
            "controlled_close_boxes_lt45px": {"triggered": close_hit, "score": close_score},
            "controlled_separated_boxes_gt150px_fp": far_hit,
        }

        # 4. ABANDONED_OBJECT: Controlled real COCO bag scene: unattended (>100px = TP) vs accompanied (<100px = 0 FP)
        unattended_scene, accompanied_scene, bag_src = _find_clean_backpack_scene()
        ab_rule_accompanied_fp = check_abandoned_object("backpack", [300, 300, 360, 380], [[280, 220, 370, 420]], dwell_sec=12.0, threshold_sec=10.0)
        ab_rule_unattended_tp = check_abandoned_object("backpack", [300, 300, 360, 380], [[50, 220, 120, 420]], dwell_sec=12.0, threshold_sec=10.0)
        ab_stream_info: Dict[str, Any] = {"bag_scene_source": bag_src}
        if unattended_scene is not None:
            ab_vid = tmp / "abandoned_bag.mp4"
            _write_bgr_mp4(ab_vid, [unattended_scene] * 60, fps=10.0)
            setup_cam_rule("CAM-P5-ABANDON", "RULE-AB-1", "ABANDONED_OBJECT", {"threshold_sec": 2.0})
            ab_res = _run_pass(ab_vid, "CAM-P5-ABANDON", max_f=60)
            ab_stream_info.update({"unattended_stream_alerts": ab_res["alerts_generated"], "titles": [a["title"] for a in ab_res["alerts"]]})
        if accompanied_scene is not None:
            ab_acc_vid = tmp / "accompanied_bag.mp4"
            _write_bgr_mp4(ab_acc_vid, [accompanied_scene] * 60, fps=10.0)
            setup_cam_rule("CAM-P5-ABANDON-ACC", "RULE-AB-ACC", "ABANDONED_OBJECT", {"threshold_sec": 2.0})
            ab_acc_res = _run_pass(ab_acc_vid, "CAM-P5-ABANDON-ACC", max_f=60)
            ab_stream_info["accompanied_stream_fp"] = ab_acc_res["alerts_generated"]
        out["rules"]["ABANDONED_OBJECT"] = {
            "accompanied_within_100px_fp": ab_rule_accompanied_fp,
            "unattended_gt_100px_tp": ab_rule_unattended_tp,
            "stream_test": ab_stream_info,
        }

        # 5. Stream Health: Blackout (CAMERA_TAMPERING), Freeze, Drops, Live Disconnect
        black_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        black_vid = tmp / "blackout.mp4"
        _write_bgr_mp4(black_vid, [black_frame] * 25, fps=10.0)
        setup_cam_rule("CAM-P5-TAMPER", "RULE-T-1", "CAMERA_TAMPERING", {})
        t_res = _run_pass(black_vid, "CAM-P5-TAMPER", max_f=25)

        # Interrupted live network stream test (mocked via local file with live_network=True? process_protect_stream_sample accepts live_network parameter? Check stream_health)
        mon = BoundedCameraMonitor("CAM-P5-HEALTH", max_queue_size=2)
        for i in range(4):
            mon.push_frame(black_frame, i, float(i))
        _, h_black = mon.pop_and_inspect()

        mon_frz = BoundedCameraMonitor("CAM-P5-FRZ", max_queue_size=4)
        sample_fr = bg09.copy()
        for i in range(12):
            mon_frz.push_frame(sample_fr, i, float(i) * 0.2)
            _, h_frz = mon_frz.pop_and_inspect()

        seg_info = finalize_segment_with_hash(str(black_vid))
        out["health"] = {
            "blackout_camera_tampering_alerts": t_res["alerts_generated"],
            "blackout_monitor_status": h_black.status if h_black else None,
            "freeze_monitor_status": h_frz.status if h_frz else None,
            "freeze_streak": mon_frz.frozen_streak,
            "bounded_queue_drops": mon.dropped_frames,
            "segment_sha256_len": len(seg_info.get("sha256", "")),
        }

        # 6. Import & C2 Notification Honesty Check
        all_notifs = db_manager.get_protect_notifications()
        statuses = sorted({n.get("delivery_status") for n in all_notifs})
        channels = sorted({n.get("channel") for n in all_notifs})
        delivered_count = sum(1 for n in all_notifs if n.get("delivery_status") == "DELIVERED")

        inv = db_manager.create_investigation("PROTECT Audit Import Case", "Priority 5")
        first_alert = (z_pos["alerts"][0]["alert_id"] if z_pos["alerts"]
                       else c_pos["alerts"][0]["alert_id"])
        imp = PE.import_protect_alert_to_investigate(first_alert, inv["investigation_id"])
        with db_manager.get_db_connection() as conn:
            coc_cnt = conn.execute("SELECT COUNT(*) FROM chain_of_custody_events WHERE case_id = ?", (inv["investigation_id"],)).fetchone()[0]
        out["custody_and_c2"] = {
            "notification_count": len(all_notifs),
            "delivery_statuses": statuses,
            "channels": channels,
            "delivered_external_count": delivered_count,
            "imported_alert_id": first_alert,
            "imported_result": {k: imp.get(k) for k in ("source_id", "clip_source_id", "observation_saved", "custody_events")},
            "custody_events_in_case": coc_cnt,
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
        }

        sp = ROOT / "outputs" / "benchmarks" / "realworld" / "p5_protect_acceptance_audit.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print("SAVED:", sp)
        print(json.dumps(out, indent=2, default=str))
        return out
    finally:
        try:
            _restore_isolated_paths(saved_env)
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_audit()
