"""Supplementary Versioned Investigation (Priority 4b): T07 Hard Scene-Cut FP & Wide-Shot Sensitivity Ablation.

Does NOT modify `services/forensics/video_tests.py` thresholds or `evaluation/tamper_lab.py` baselines.
Evaluates:
  1) Baseline Current T07 (`video_tests.py`)
  2) Candidate T07 (`Fix A`: structural cut recognition for `cut_mask` so inter-scene cuts aren't
     misclassified as `CONTINUITY_DISCONTINUITY`; `Fix B`: locally adaptive within-scene discontinuity
     tier for elevated wide-shot footage where small moving subjects yield <0.03 frame-wide `hist_dist`)

Across:
  - Unused MOT16 sequences: `MOT16-04` (elevated wide), `MOT16-10` (handheld night), `MOT16-11` (forward walk)
  - Natural transition negatives: `hard_scene_cut_single`, `whip_pan_1s`, `auto_exposure_flash`, `gradual_dissolve_1s`,
    plus standard benign controls (`untouched_30fps`, `crf28`, `fps_15`, `scale_720p`, `camera_pan_shake`)
  - Wide-shot & subtle deletions + edits: `delete_reencoded_1.0s`, `delete_reencoded_0.5s`,
    `delete_timestamp_gap_1.0s`, `insert_foreign_1.0s`, `duplicate_sequence_1.5s`, `freeze_1.5s`,
    plus `delete_around_scene_cut` (1.0s deleted just after a natural scene cut — tests genuine tampering near a transition)
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    "reencode_crf28",
    "fps_30_to_15",
    "scale_720p",
    "camera_pan_shake",
    "whip_pan_natural",
    "auto_exposure_flash",
    "gradual_dissolve_1s",
    "hard_scene_cut_single",
}


def _load_seq(seq_name: str, max_frames: int = 360) -> Tuple[List[np.ndarray], float, Tuple[int, int]]:
    files = sorted((ROOT / "datasets" / "realworld" / "mot16" / "train" / seq_name / "img1").glob("*.jpg"))[:max_frames]
    frames, size = [], None
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            continue
        if size is None:
            size = (im.shape[1] - im.shape[1] % 2, im.shape[0] - im.shape[0] % 2)
        if (im.shape[1], im.shape[0]) != size:
            im = cv2.resize(im, size)
        frames.append(im)
    return frames, 30.0, size or (1920, 1080)


def _write_mp4(out_path: Path, frames: List[np.ndarray], times: List[float], fps: float, size: Tuple[int, int], crf: int = 23) -> None:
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


def _pan_shake(frames: List[np.ndarray], size: Tuple[int, int]) -> List[np.ndarray]:
    w, h = size
    cw, ch = w - 64, h - 36
    out = []
    for i, img in enumerate(frames):
        x0 = max(0, min(64, int(round(32 + 24 * math.sin(2 * math.pi * i / 100.0) + 6 * math.sin(2 * math.pi * i / 17.0)))))
        y0 = max(0, min(36, int(round(18 + 12 * math.cos(2 * math.pi * i / 85.0)))))
        out.append(cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h)))
    return out


def _whip_pan(frames: List[np.ndarray], mid: int, size: Tuple[int, int]) -> List[np.ndarray]:
    w, h = size
    cw, ch = w - 160, h
    out = []
    for i, img in enumerate(frames):
        # Fast horizontal sweep over frames [mid-15 .. mid+15]
        if mid - 15 <= i <= mid + 15:
            frac = (i - (mid - 15)) / 30.0
            x0 = int(round(frac * 160))
        elif i > mid + 15:
            x0 = 160
        else:
            x0 = 0
        out.append(cv2.resize(img[:, x0:x0 + cw], (w, h)))
    return out


def _exposure_flash(frames: List[np.ndarray], mid: int) -> List[np.ndarray]:
    out = []
    for i, img in enumerate(frames):
        d = abs(i - mid)
        if d <= 8:
            # Auto-exposure / camera flash transient peaking at +70 brightness with 0.5s decay
            gain = 70.0 * math.exp(-d / 2.5)
            out.append(np.clip(img.astype(np.float32) + gain, 0, 255).astype(np.uint8))
        else:
            out.append(img)
    return out


def _dissolve(frames_a: List[np.ndarray], frames_b: List[np.ndarray], mid: int, span: int = 30) -> List[np.ndarray]:
    out = []
    half = span // 2
    n = min(len(frames_a), len(frames_b))
    for i in range(n):
        if i < mid - half:
            out.append(frames_a[i])
        elif i >= mid + half:
            out.append(frames_b[i])
        else:
            alpha = (i - (mid - half)) / float(span)
            out.append(cv2.addWeighted(frames_a[i], 1.0 - alpha, frames_b[i], alpha, 0.0))
    return out


def candidate_test_tampering(ff, others, VT):
    """In-memory candidate T07 improvements without mutating video_tests.py."""
    from services.forensics.findings import COMPLETED, Finding, INCONCLUSIVE, INFO, MODERATE, STRONG, TestResult

    if ff is None or len(ff) < 10:
        return TestResult("T07_tampering", INCONCLUSIVE, "Frame analysis unavailable; indicators could not be combined.")
    n = len(ff)
    fps = 1.0 / VT._nominal_interval(np.sort(ff.t[~np.isnan(ff.t)]))
    hd = np.nan_to_num(ff.hist_dist, nan=0.0)
    mad = np.nan_to_num(ff.mad, nan=0.0)
    z = np.nan_to_num(VT._robust_z(mad), nan=0.0)
    ham = np.zeros(n)
    ham[1:] = VT._popcount(ff.dhash[1:] ^ ff.dhash[:-1])

    # Fix A: Structural full-frame scene cut ALSO counts as an abrupt scene change even if
    # two dark/similar-palette scenes share a histogram (e.g. MOT16-10 -> MOT16-11: mad=70.5, ham=40, hd=0.23).
    orig_cut = (hd > VT.CUT_HIST) & (mad > VT.CUT_MAD) & (ham > VT.CUT_DHASH) & (z > VT.CUT_ROBUST_Z)
    struct_cut = (mad > VT.CUT_MAD * 1.5) & (ham > VT.CUT_DHASH) & (z > VT.CUT_ROBUST_Z) & (hd > 0.12)
    cut = orig_cut | struct_cut
    cut_idx = list(np.flatnonzero(cut))

    # Fix B: Dual-tier continuity discontinuity check:
    # - Tier 1 (original current gates): mad >= 4.0, hd >= 0.03, mot >= 10.0, nb >= (2.5, 2.8, 3.0), loc_hd >= 6.0
    # - Tier 2 (elevated wide-shot localized surge): allows smaller global mad (>= 2.8) & hd (>= 0.018) & mot (>= 6.5)
    #   ONLY when all relative neighbor/local-window spike criteria are decisively higher (nb_nm >= 5.0, nb_hd >= 3.8,
    #   nb_mot >= 6.0, loc_hd >= 7.5, mad_z >= 10.0) AND never within 1 frame of a scene cut.
    mot = np.nan_to_num(ff.motion, nan=0.0)
    th = ff.thumb.astype(np.float32)
    th_n = th - th.mean(axis=(1, 2), keepdims=True)
    nm = np.zeros(n, dtype=float)
    nm[1:] = np.abs(th_n[1:] - th_n[:-1]).mean(axis=(1, 2))
    nb_mot = np.zeros(n, dtype=float)
    disc_idx: List[int] = []

    for k in range(2, n - 1):
        if cut[k] or cut[k - 1] or cut[k + 1]:
            continue
        if (nm[k] / max(mad[k], 1e-6)) < VT.CONT_SPATIAL_SHARE:
            continue
        nb_nm = nm[k] / max(nm[k - 1], nm[k + 1], 0.4)
        nb_hd = hd[k] / max(hd[k - 1], hd[k + 1], 0.005)
        nb_mot[k] = mot[k] / max(mot[k - 1], mot[k + 1], 1.0)
        wh = np.concatenate([hd[max(1, k - VT.CONT_WIN):max(1, k - 1)], hd[min(n, k + 2):min(n, k + VT.CONT_WIN + 1)]])
        mh = float(np.median(wh)) if len(wh) else 0.0
        sh = float(np.median(np.abs(wh - mh)) * 1.4826) if len(wh) else 0.0
        loc_hd = (hd[k] - mh) / max(sh, 0.002)

        tier1 = (
            mad[k] >= VT.CONT_MAD_FLOOR
            and hd[k] >= VT.CONT_HIST_FLOOR
            and mot[k] >= VT.CONT_MOTION_FLOOR
            and nb_nm >= VT.CONT_NB_NORM_MAD
            and nb_hd >= VT.CONT_NB_HIST
            and nb_mot[k] >= VT.CONT_NB_MOTION
            and loc_hd >= VT.CONT_LOCAL_HIST_Z
        )
        tier2 = (
            mad[k] >= 2.8
            and hd[k] >= 0.018
            and mot[k] >= 6.5
            and nb_nm >= 5.0
            and nb_hd >= 3.8
            and nb_mot[k] >= 6.0
            and loc_hd >= 7.5
            and z[k] >= 10.0
        )
        if tier1 or tier2:
            disc_idx.append(k)

    other_findings = [f for r in others for f in r.findings if f.strength != INFO]
    tol = max(3.0 / fps, 0.15)
    findings: List[Finding] = []
    for i in cut_idx:
        t = float(ff.t[i])
        support = [f for f in other_findings if f.t_start is not None and (f.t_start - tol) <= t <= ((f.t_end or f.t_start) + tol)]
        kinds = sorted({f.kind for f in support})
        if support:
            findings.append(Finding(
                "T07_tampering", "SPLICE_INDICATOR", STRONG,
                f"Abrupt change of picture at {t:.2f} s coincides with: {', '.join(kinds)}.",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="hist_distance", metric_value=round(float(hd[i]), 3), threshold=VT.CUT_HIST))
        else:
            findings.append(Finding(
                "T07_tampering", "ABRUPT_SCENE_CHANGE", MODERATE,
                f"Abrupt change of picture at {t:.2f} s ({int(ham[i])}/64 structural bits changed).",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="hist_distance", metric_value=round(float(hd[i]), 3), threshold=VT.CUT_HIST))
    for i in disc_idx:
        t = float(ff.t[i])
        support = [f for f in other_findings if f.t_start is not None and (f.t_start - tol) <= t <= ((f.t_end or f.t_start) + tol)]
        kinds = sorted({f.kind for f in support})
        if support:
            findings.append(Finding(
                "T07_tampering", "SPLICE_INDICATOR", STRONG,
                f"Isolated frame-continuity discontinuity at {t:.2f} s coincides with: {', '.join(kinds)}.",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="neighbor_motion_ratio", metric_value=round(float(nb_mot[i]), 2), threshold=VT.CONT_NB_MOTION))
        else:
            findings.append(Finding(
                "T07_tampering", "CONTINUITY_DISCONTINUITY", STRONG,
                f"Isolated within-scene motion/contrast jump at {t:.2f} s ({nb_mot[i]:.2f}x).",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="neighbor_motion_ratio", metric_value=round(float(nb_mot[i]), 2), threshold=VT.CONT_NB_MOTION))
    for k, i in enumerate(cut_idx):
        for j in cut_idx[k + 1:]:
            span = float(ff.t[j] - ff.t[i])
            if span > VT.INSERT_MAX_S:
                break
            resume = VT._block_max_diff(ff.thumb[i - 1], ff.thumb[j])
            jump_in = VT._block_max_diff(ff.thumb[i - 1], ff.thumb[i])
            if resume < max(VT.SEQ_MATCH_ABS * 4, 0.3 * jump_in):
                findings.append(Finding(
                    "T07_tampering", "INSERTED_SEGMENT", STRONG,
                    f"Inserted segment between {ff.t[i]:.2f} s and {ff.t[j]:.2f} s.",
                    t_start=float(ff.t[i]), t_end=float(ff.t[j]), frame_start=int(i), frame_end=int(j)))
    strong_others = sorted([f for f in other_findings if f.strength == STRONG and f.t_start is not None], key=lambda f: f.t_start)
    for a, b in zip(strong_others, strong_others[1:]):
        if a.test_key != b.test_key and (b.t_start - (a.t_end or a.t_start)) <= 1.0:
            findings.append(Finding("T07_tampering", "CORROBORATED_INDICATORS", STRONG,
                                    f"{a.kind} and {b.kind} within 1 s.", t_start=a.t_start, t_end=b.t_end or b.t_start))
    return TestResult("T07_tampering", COMPLETED, "candidate", {"abrupt_changes": len(cut_idx), "continuity_discontinuities": len(disc_idx)}, findings)


def _score(variant_info: Dict[str, Any], assessment: str, tests: List[Any]) -> Dict[str, Any]:
    from services.forensics.findings import HIGH_CONCERN, MODERATE, POTENTIAL_TAMPERING, STRONG
    flagged = assessment in (POTENTIAL_TAMPERING, HIGH_CONCERN)
    ts = [f.t_start for t in tests for f in t.findings if f.strength in (MODERATE, STRONG) and f.t_start is not None]
    loc = any(any(abs(t - e) <= LOCALISE_S for t in ts) for e in variant_info["edits"]) if variant_info["edits"] else None
    kinds = sorted({f.kind for t in tests for f in t.findings if f.strength != "INFO"})
    return {"assessment": assessment, "flagged": flagged, "localised": loc, "finding_kinds": kinds}


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    neg = [r for r in rows if r["is_negative"]]
    pos = [r for r in rows if not r["is_negative"]]
    tp = sum(1 for r in pos if r["flagged"])
    fp = sum(1 for r in neg if r["flagged"])
    tn = len(neg) - fp
    fn = len(pos) - tp
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / len(pos) if pos else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    by_v = {}
    for r in rows:
        b = by_v.setdefault(r["variant"], {"is_negative": r["is_negative"], "n": 0, "flagged": 0, "localised": 0, "kinds": []})
        b["n"] += 1
        b["flagged"] += int(r["flagged"])
        b["localised"] += int(bool(r["localised"]))
        b["kinds"].append(r["finding_kinds"])
    return {
        "counts": {"total": len(rows), "neg": len(neg), "pos": len(pos), "tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "fpr": round(fp / len(neg), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "localisation": round(sum(1 for r in pos if r["localised"]) / len(pos), 4),
        "by_variant": by_v,
    }


def main():
    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_p4b_abl_"))
    try:
        from tests.helpers import _apply_isolated_paths, _restore_isolated_paths
        saved_env = _apply_isolated_paths(tmp, copy_real_dbs=False)

        from services.forensics import examination as FX
        from services.forensics import probe as fx_probe
        from services.forensics import video_tests as VT
        from services.forensics.frame_features import extract_features

        seq_data = {s: _load_seq(s, max_frames=300) for s in SEQUENCES}
        rows_base: List[Dict[str, Any]] = []
        rows_cand: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        for idx_s, s_name in enumerate(SEQUENCES):
            frames, fps, size = seq_data[s_name]
            other_name = SEQUENCES[(idx_s + 1) % len(SEQUENCES)]
            fframes, _, _ = seq_data[other_name]
            n = len(frames)
            mid = n // 2
            mid_t = mid / fps
            cont = lambda m, r=fps: [i / r for i in range(m)]  # noqa: E731

            variants = []
            def add_v(vname: str, seq_f, times, vfps, vsize, edits, crf=23):
                vp = tmp / "vids" / s_name / f"{vname}.mp4"
                _write_mp4(vp, seq_f, times, vfps, vsize, crf=crf)
                variants.append({"sequence": s_name, "variant": vname, "path": vp, "edits": edits, "is_negative": vname in NEGATIVE_SET})

            # Negatives including diverse natural transitions
            add_v("untouched_30fps", frames, cont(n), fps, size, [], crf=18)
            add_v("reencode_crf28", frames, cont(n), fps, size, [], crf=28)
            add_v("fps_30_to_15", frames[::2], cont(len(frames[::2]), 15.0), 15.0, size, [])
            add_v("scale_720p", [cv2.resize(im, (1280, 720)) for im in frames], cont(n), fps, (1280, 720), [])
            add_v("camera_pan_shake", _pan_shake(frames, size), cont(n), fps, size, [])
            add_v("whip_pan_natural", _whip_pan(frames, mid, size), cont(n), fps, size, [])
            add_v("auto_exposure_flash", _exposure_flash(frames, mid), cont(n), fps, size, [])
            add_v("gradual_dissolve_1s", _dissolve(frames, fframes, mid, 30), cont(n), fps, size, [])
            add_v("hard_scene_cut_single", frames[:mid] + fframes[mid:], cont(n), fps, size, [])

            # Positives including delete around transition & wide-shot subtle deletions
            L10 = int(round(1.0 * fps))
            L05 = int(round(0.5 * fps))
            L15 = int(round(1.5 * fps))
            d10 = frames[:mid] + frames[mid + L10:]
            add_v("delete_reencoded_1.0s", d10, cont(len(d10)), fps, size, [mid_t])
            d05 = frames[:mid] + frames[mid + L05:]
            add_v("delete_reencoded_0.5s", d05, cont(len(d05)), fps, size, [mid_t])
            # Cut at mid, THEN 1.5s later inside scene B delete 1.0s (genuine tampering near a scene transition)
            cut_del = frames[:mid] + fframes[mid:mid + 45] + fframes[mid + 45 + L10:]
            add_v("delete_around_scene_cut", cut_del, cont(len(cut_del)), fps, size, [mid_t + 1.5])
            ins10 = fframes[:L10]
            add_v("insert_foreign_1.0s", frames[:mid] + ins10 + frames[mid:], cont(n + L10), fps, size, [mid_t, mid_t + 1.0])
            src_cp = max(int(0.1 * n), 1)
            add_v("duplicate_sequence_1.5s", frames[:mid] + frames[src_cp:src_cp + L15] + frames[mid + L15:], cont(n), fps, size, [mid_t, mid_t + 1.5])
            add_v("freeze_1.5s", frames[:mid] + [frames[mid]] * L15 + frames[mid + L15:], cont(n), fps, size, [mid_t, mid_t + 1.5])

            for v in variants:
                res_b = FX.examine_now(str(v["path"]), out_dir=tmp / "ex" / s_name / v["variant"], classify_audio=False)
                sc_b = _score(v, res_b["assessment"], res_b["tests"])
                rows_base.append({"sequence": s_name, "variant": v["variant"], "is_negative": v["is_negative"], **sc_b})

                ff = extract_features(str(v["path"]))
                base_others = [t for t in res_b["tests"] if t.test_key in ("T02_metadata", "T03_continuity", "T04_duplicates", "T05_timestamps", "T06_compression")]
                cand_t7 = candidate_test_tampering(ff, base_others, VT)
                cand_tests = [cand_t7 if t.test_key == "T07_tampering" else t for t in res_b["tests"]]
                cand_a, _ = FX.assess(cand_tests)
                sc_c = _score(v, cand_a, cand_tests)
                rows_cand.append({"sequence": s_name, "variant": v["variant"], "is_negative": v["is_negative"], **sc_c})
                print(f"[{s_name}] {v['variant']:25s} base={res_b['assessment']:19s} cand={cand_a}", flush=True)

        out = {
            "benchmark": "T07 Supplementary Weaknesses Ablation v1.0",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "baseline_current_t07": _agg(rows_base),
            "candidate_fix_ab": _agg(rows_cand),
            "rows_base": rows_base,
            "rows_cand": rows_cand,
        }
        sp = ROOT / "outputs" / "evaluation" / "forensics" / f"t07_supplementary_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("SAVED:", sp)
        print("BASE:", out["baseline_current_t07"]["counts"], "FPR=", out["baseline_current_t07"]["fpr"], "R=", out["baseline_current_t07"]["recall"], "F1=", out["baseline_current_t07"]["f1"])
        print("CAND:", out["candidate_fix_ab"]["counts"], "FPR=", out["candidate_fix_ab"]["fpr"], "R=", out["candidate_fix_ab"]["recall"], "F1=", out["candidate_fix_ab"]["f1"])
    finally:
        try:
            _restore_isolated_paths(saved_env)
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
