"""Separately versioned Priority 4 Independent T07 Forensic Validation.

Evaluates Current T07 (with `_find_continuity_discontinuities`) vs Original T07
(from `backup_t07_continuity_20261203_162054/services/forensics/video_tests.py`)
on unused MOT16 sequences (`MOT16-04`, `MOT16-10`, `MOT16-11`), covering:
- Negative controls: untouched 30fps, CRF 23/28 re-encoding, FPS conversion (15/24 fps),
  resolution scaling (720p), camera panning/shake, smooth exposure ramp, pan+15fps+CRF28,
  and single hard scene cut (`hard_scene_cut_single` — measured separately too).
- Positive subtle manipulations (<1.5s & standard): 1.0s & 0.5s continuous re-encoded deletions,
  1.0s timestamp-gap deletion, 1.0s foreign insertion, 1.5s duplicate sequence, 1.5s freeze.

Uses isolated temporary storage (`tests.helpers._apply_isolated_paths`) and never touches
production databases, production thresholds, or original `evaluation/tamper_lab.py` benchmarks.
"""

from __future__ import annotations

import importlib.util
import json
import math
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
LOCALISE_S = 1.0
SEQUENCES = ["MOT16-04", "MOT16-10", "MOT16-11"]
NEGATIVE_SET = {
    "untouched_30fps",
    "reencode_crf23",
    "reencode_crf28",
    "fps_30_to_15",
    "fps_30_to_24",
    "scale_720p",
    "camera_pan_shake",
    "lighting_ramp",
    "pan_plus_crf28_15fps",
    "hard_scene_cut_single",
}


def _load_seq_frames(seq_name: str, max_frames: int = 600) -> Tuple[List[np.ndarray], float, Tuple[int, int]]:
    img_dir = ROOT / "datasets" / "realworld" / "mot16" / "train" / seq_name / "img1"
    files = sorted(img_dir.glob("*.jpg"))[:max_frames]
    frames = []
    size = None
    for f in files:
        arr = cv2.imread(str(f))
        if arr is None:
            continue
        if size is None:
            size = (arr.shape[1] - arr.shape[1] % 2, arr.shape[0] - arr.shape[0] % 2)
        if (arr.shape[1], arr.shape[0]) != size:
            arr = cv2.resize(arr, size)
        frames.append(arr)
    return frames, 30.0, size or (1920, 1080)


def _write_mp4(
    out_path: Path,
    frames: List[np.ndarray],
    times: List[float],
    fps: float,
    size: Tuple[int, int],
    crf: int = 20,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(out_path), mode="w")
    st = c.add_stream("libx264", rate=Fraction(round(fps * 1000), 1000))
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    st.time_base = TB
    st.options = {"crf": str(crf), "preset": "veryfast"}
    for arr, t_val in zip(frames, times):
        if (arr.shape[1], arr.shape[0]) != size:
            arr = cv2.resize(arr, size)
        fr = av.VideoFrame.from_ndarray(arr, format="bgr24")
        fr.pts = int(round(t_val / TB))
        fr.time_base = TB
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()


def _pan_shake_frames(frames: List[np.ndarray], size: Tuple[int, int]) -> List[np.ndarray]:
    w, h = size
    cw, ch = w - 64, h - 36
    out = []
    for i, img in enumerate(frames):
        dx = int(round(24 * math.sin(2 * math.pi * i / 120.0) + 6 * math.sin(2 * math.pi * i / 17.0)))
        dy = int(round(12 * math.cos(2 * math.pi * i / 95.0) + 4 * math.cos(2 * math.pi * i / 13.0)))
        x0 = max(0, min(64, 32 + dx))
        y0 = max(0, min(36, 18 + dy))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        out.append(cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR))
    return out


def _lighting_ramp_frames(frames: List[np.ndarray], mid: int, fps: float) -> List[np.ndarray]:
    out = []
    half_w = int(fps)
    for i, img in enumerate(frames):
        dist = abs(i - mid)
        if dist <= half_w:
            delta = 35.0 * (1.0 - dist / max(half_w, 1))
            out.append(np.clip(img.astype(np.float32) + delta, 0, 255).astype(np.uint8))
        else:
            out.append(img)
    return out


def _score_assessment(variant_info: Dict[str, Any], assessment: str, tests: List[Any], reason: str) -> Dict[str, Any]:
    from services.forensics.findings import HIGH_CONCERN, MODERATE, POTENTIAL_TAMPERING, STRONG

    flagged = assessment in (POTENTIAL_TAMPERING, HIGH_CONCERN)
    ts = [
        f.t_start
        for t in tests
        for f in t.findings
        if f.strength in (MODERATE, STRONG) and f.t_start is not None
    ]
    localised = any(any(abs(t - e) <= LOCALISE_S for t in ts) for e in variant_info["edits"]) if variant_info["edits"] else None
    t7 = next((t for t in tests if t.test_key == "T07_tampering"), None)
    finding_kinds = sorted({f.kind for t in tests for f in t.findings if f.strength != "INFO"})
    return {
        "assessment": assessment,
        "flagged": flagged,
        "localised": localised,
        "strong": sum(1 for t in tests for f in t.findings if f.strength == STRONG),
        "moderate": sum(1 for t in tests for f in t.findings if f.strength == MODERATE),
        "finding_kinds": finding_kinds,
        "t7_summary": t7.summary if t7 else "",
        "reason": reason,
    }


def _aggregate(rows: List[Dict[str, Any]], exclude_variants: set = None) -> Dict[str, Any]:
    filt = [r for r in rows if not exclude_variants or r["variant"] not in exclude_variants]
    neg = [r for r in filt if r["is_negative"]]
    pos = [r for r in filt if not r["is_negative"]]
    tp = sum(1 for r in pos if r["flagged"])
    fn = len(pos) - tp
    fp = sum(1 for r in neg if r["flagged"])
    tn = len(neg) - fp
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    loc = sum(1 for r in pos if r["localised"]) / len(pos) if pos else None
    fpr = fp / len(neg) if neg else None
    acc = (tp + tn) / len(filt) if filt else None

    by_variant: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        b = by_variant.setdefault(r["variant"], {"is_negative": r["is_negative"], "n": 0, "flagged": 0, "localised": 0, "kinds": []})
        b["n"] += 1
        b["flagged"] += int(r["flagged"])
        b["localised"] += int(bool(r["localised"]))
        b["kinds"].append(r["finding_kinds"])
    for b in by_variant.values():
        b["rate"] = round(b["flagged"] / b["n"], 4)
        b["loc_rate"] = round(b["localised"] / b["n"], 4) if not b["is_negative"] else None

    return {
        "counts": {"total": len(filt), "neg": len(neg), "pos": len(pos), "tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "false_positive_rate": round(fpr, 4) if fpr is not None else None,
        "precision": round(prec, 4),
        "recall_detection_rate": round(rec, 4),
        "f1_score": round(f1, 4),
        "localisation_rate": round(loc, 4) if loc is not None else None,
        "accuracy": round(acc, 4) if acc is not None else None,
        "by_variant": by_variant,
    }


def run_audit() -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_p4_t07_"))
    try:
        from tests.helpers import _apply_isolated_paths, _restore_isolated_paths
        saved_env = _apply_isolated_paths(tmp, copy_real_dbs=False)

        from core.config import OUTPUT_DIR as ISO_OUT
        from services.forensics import examination as FX
        from services.forensics import probe as fx_probe
        from services.forensics.frame_features import extract_features

        # Load untouched Original T07 from backup
        orig_vt_path = ROOT / "backup_t07_continuity_20261203_162054" / "services" / "forensics" / "video_tests.py"
        spec = importlib.util.spec_from_file_location("orig_video_tests_backup", str(orig_vt_path))
        orig_vt = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(orig_vt)

        seq_data = {s: _load_seq_frames(s, max_frames=450) for s in SEQUENCES}
        print("Loaded sequences:", {k: len(v[0]) for k, v in seq_data.items()}, flush=True)
        rows_current: List[Dict[str, Any]] = []
        rows_original: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        vids_dir = tmp / "videos"
        exam_dir = tmp / "exam_out"

        for idx_s, s_name in enumerate(SEQUENCES):
            frames, fps, size = seq_data[s_name]
            foreign_name = SEQUENCES[(idx_s + 1) % len(SEQUENCES)]
            fframes, _, _ = seq_data[foreign_name]
            n = len(frames)
            mid = n // 2
            mid_t = mid / fps
            cont = lambda m, r=fps: [i / r for i in range(m)]  # noqa: E731

            variants: List[Dict[str, Any]] = []
            def add_v(vname: str, seq_f: List[np.ndarray], times: List[float], vfps: float, vsize: Tuple[int, int], edits: List[float], crf: int = 20):
                vp = vids_dir / s_name / f"{vname}.mp4"
                _write_mp4(vp, seq_f, times, vfps, vsize, crf=crf)
                variants.append({"sequence": s_name, "variant": vname, "path": vp, "edits": edits, "is_negative": vname in NEGATIVE_SET})

            # Negatives
            add_v("untouched_30fps", frames, cont(n, 30.0), 30.0, size, [], crf=18)
            add_v("reencode_crf23", frames, cont(n, 30.0), 30.0, size, [], crf=23)
            add_v("reencode_crf28", frames, cont(n, 30.0), 30.0, size, [], crf=28)
            f15 = frames[::2]
            add_v("fps_30_to_15", f15, cont(len(f15), 15.0), 15.0, size, [], crf=23)
            idx24 = [int(round(i * 30.0 / 24.0)) for i in range(int(n * 24 / 30)) if int(round(i * 30.0 / 24.0)) < n]
            f24 = [frames[k] for k in idx24]
            add_v("fps_30_to_24", f24, cont(len(f24), 24.0), 24.0, size, [], crf=23)
            f720 = [cv2.resize(im, (1280, 720)) for im in frames]
            add_v("scale_720p", f720, cont(len(f720), 30.0), 30.0, (1280, 720), [], crf=23)
            pan_f = _pan_shake_frames(frames, size)
            add_v("camera_pan_shake", pan_f, cont(len(pan_f), 30.0), 30.0, size, [], crf=23)
            pan15 = pan_f[::2]
            add_v("pan_plus_crf28_15fps", pan15, cont(len(pan15), 15.0), 15.0, size, [], crf=28)
            lr_f = _lighting_ramp_frames(frames, mid, fps)
            add_v("lighting_ramp", lr_f, cont(len(lr_f), 30.0), 30.0, size, [], crf=23)
            cut_f = frames[:mid] + fframes[mid:]
            add_v("hard_scene_cut_single", cut_f, cont(len(cut_f), 30.0), 30.0, size, [], crf=23)

            # Positives (including subtle <1.5s continuous deletions)
            L10 = int(round(1.0 * fps))
            L05 = int(round(0.5 * fps))
            L15 = int(round(1.5 * fps))
            d10 = frames[:mid] + frames[mid + L10:]
            add_v("delete_reencoded_1.0s", d10, cont(len(d10), 30.0), 30.0, size, [mid_t], crf=23)
            d05 = frames[:mid] + frames[mid + L05:]
            add_v("delete_reencoded_0.5s", d05, cont(len(d05), 30.0), 30.0, size, [mid_t], crf=23)
            idx_gap = list(range(mid)) + list(range(mid + L10, n))
            add_v("delete_timestamp_gap_1.0s", [frames[i] for i in idx_gap], [i / fps for i in idx_gap], 30.0, size, [mid_t], crf=23)
            ins10 = fframes[:L10]
            seq_ins = frames[:mid] + ins10 + frames[mid:]
            add_v("insert_foreign_1.0s", seq_ins, cont(len(seq_ins), 30.0), 30.0, size, [mid_t, mid_t + 1.0], crf=23)
            src_cp = max(int(0.1 * n), 1)
            seq_dup = frames[:mid] + frames[src_cp:src_cp + L15] + frames[mid + L15:]
            add_v("duplicate_sequence_1.5s", seq_dup, cont(len(seq_dup), 30.0), 30.0, size, [mid_t, mid_t + 1.5], crf=23)
            seq_frz = frames[:mid] + [frames[mid]] * L15 + frames[mid + L15:]
            add_v("freeze_1.5s", seq_frz, cont(len(seq_frz), 30.0), 30.0, size, [mid_t, mid_t + 1.5], crf=23)

            for v in variants:
                # 1) Evaluate Current T07 through full examine_now
                cur_res = FX.examine_now(str(v["path"]), out_dir=exam_dir / s_name / v["variant"], classify_audio=False)
                cur_scored = _score_assessment(v, cur_res["assessment"], cur_res["tests"], cur_res["reason"])
                rows_current.append({"sequence": s_name, "variant": v["variant"], "is_negative": v["is_negative"], **cur_scored})

                # 2) Evaluate Original T07 (backup before continuity fix) on identical probe + decoded FrameFeatures
                pr = fx_probe.probe(str(v["path"]))
                ff = extract_features(str(v["path"])) if pr.ok and pr.video else None
                base_others = [t for t in cur_res["tests"] if t.test_key in ("T02_metadata", "T03_continuity", "T04_duplicates", "T05_timestamps", "T06_compression")]
                orig_t7 = orig_vt.test_tampering(ff, base_others)
                orig_tests = [orig_t7 if t.test_key == "T07_tampering" else t for t in cur_res["tests"]]
                orig_assess, orig_reason = FX.assess(orig_tests)
                orig_scored = _score_assessment(v, orig_assess, orig_tests, orig_reason)
                rows_original.append({"sequence": s_name, "variant": v["variant"], "is_negative": v["is_negative"], **orig_scored})
                print(f"[{s_name}] {v['variant']:26s} cur={cur_res['assessment']:19s} orig={orig_assess}", flush=True)

        elapsed = round(time.perf_counter() - t0, 1)
        out = {
            "benchmark": "T07 Independent Validation v1.0 (MOT16-04, MOT16-10, MOT16-11)",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "sequences": SEQUENCES,
            "total_clips_per_engine": len(rows_current),
            "elapsed_s": elapsed,
            "current_t07_all_controls": _aggregate(rows_current),
            "current_t07_excl_scene_cut": _aggregate(rows_current, exclude_variants={"hard_scene_cut_single"}),
            "original_t07_all_controls": _aggregate(rows_original),
            "original_t07_excl_scene_cut": _aggregate(rows_original, exclude_variants={"hard_scene_cut_single"}),
            "rows_current": rows_current,
            "rows_original": rows_original,
        }
        save_path = ROOT / "outputs" / "evaluation" / "forensics" / f"t07_independent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        out["saved_path"] = str(save_path)
        return out
    finally:
        try:
            _restore_isolated_paths(saved_env)
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    result = run_audit()
    print("SAVED:", result["saved_path"], "ELAPSED_S:", result["elapsed_s"])
    for key in ("current_t07_all_controls", "current_t07_excl_scene_cut", "original_t07_all_controls", "original_t07_excl_scene_cut"):
        m = result[key]
        print(f"[{key}] FPR={m['false_positive_rate']} P={m['precision']} R={m['recall_detection_rate']} F1={m['f1_score']} LOC={m['localisation_rate']} counts={m['counts']}")
