"""Video forensic tests 1-7 and 11 (within one file).

Design rules
* Thresholds are explicit constants and every finding states metric, value and
  threshold. There are no invented confidence scores.
* Ordinary phenomena are not tampering: variable frame rate, B-frame reordering,
  static scenes, re-encoding/forwarding and lighting changes are reported as context
  (info/weak), never as anomalies on their own.
* "Strong" is reserved for indicators that normal recording does not produce on its
  own (e.g. a multi-second presentation gap in an otherwise regular stream, a repeated
  sequence of moving frames, decode-order violations).
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.forensics.findings import (COMPLETED, FAILED, INCONCLUSIVE, INFO, MODERATE, STRONG, WEAK,
                                         Finding, TestResult)
from services.forensics.frame_features import FrameFeatures
from services.forensics.frame_features import block_max_diff as _block_max_diff
from services.forensics.probe import ProbeResult, presentation_intervals

# ---- thresholds (seconds / ratios / 0-255 luminance units) ----
GAP_FACTOR = 4.0             # interval > 4x nominal ...
GAP_MIN_S = 0.25             # ... and > 0.25 s counts as a presentation gap
GAP_STRONG_S = 1.0           # gaps of >= 1 s are strong
MOTION_BLOCK = 2.0           # local (block-max) change above this = something is moving
FROZEN_BLOCK = 0.6           # local change below this = picture effectively unchanged
FREEZE_MIN_S = 0.5           # identical frames for >= 0.5 s ...
FREEZE_STRONG_S = 1.5        # ... >= 1.5 s with motion on both sides is strong
SEQ_HAMMING = 6              # perceptual hashes within 6 bits are candidate matches (re-encoding noise)
SEQ_MIN_FRAMES = 8           # a repeated run must be >= 8 frames ...
SEQ_MIN_S = 0.3              # ... and >= 0.3 s
SEQ_STRONG_S = 0.8
SEQ_MATCH_RATIO = 0.35        # copy must match its source far closer than consecutive frames differ
SEQ_MATCH_ABS = 4.0           # (block-max luminance difference on 32x18 thumbnails)
SEQ_RUN_MOTION = 2.5          # the run itself must contain real (local) motion
CUT_HIST = 0.35              # histogram distance floor for an abrupt change
CUT_MAD = 12.0               # luminance change floor for an abrupt change
CUT_DHASH = 20               # structural change (bits of 64) to rule out lighting changes
CUT_ROBUST_Z = 10.0          # and an outlier vs this video's own frame-to-frame changes
# Same-scene temporal splice / deletion where timestamps were made continuous by re-encoding:
CONT_MAD_FLOOR = 4.0         # minimum frame luminance shift at a deletion cut
CONT_HIST_FLOOR = 0.03       # minimum histogram shift at a deletion cut
CONT_MOTION_FLOOR = 10.0     # minimum block-max thumbnail change (excludes smooth slow scenes)
CONT_NB_NORM_MAD = 2.5       # demeaned thumbnail jump vs immediate neighbors (rejects global lighting steps)
CONT_NB_HIST = 2.8           # histogram jump vs immediate neighbors
CONT_NB_MOTION = 3.0         # block-max motion jump vs immediate neighbors
CONT_LOCAL_HIST_Z = 6.0      # local sliding-window z-score of histogram shift
CONT_SPATIAL_SHARE = 0.45    # demeaned-thumb diff / raw mad >= 0.45 (rejects global exposure/lighting steps)
CONT_WIN = 15                # +/- frames for local baseline window (excluding +/- 1 around candidate)
SIZE_SHIFT_RATIO = 3.0       # median P-frame size changes by > 3x across a boundary
OBSTRUCT_EDGE = 0.004        # < 0.4 % edge pixels ...
OBSTRUCT_STD = 10.0          # ... and near-uniform luminance = blank/covered view
OBSTRUCT_MIN_S = 1.0
INSERT_MAX_S = 15.0          # max length of an inserted segment (A | B | A pattern)


def _robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) or 1e-6
    return (x - med) / (1.4826 * mad)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end] inclusive index ranges where mask is True."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _timed(fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            r = fn(*a, **k)
        except Exception as exc:  # a failing test is reported, never hidden
            key = fn.__name__.replace("test_", "")
            r = TestResult(TEST_KEYS.get(key, key), FAILED, f"Test failed to run: {exc}")
        r.duration_s = round(time.perf_counter() - t0, 3)
        return r
    return wrap


TEST_KEYS = {"metadata": "T02_metadata", "timestamps": "T05_timestamps", "continuity": "T03_continuity",
             "duplicates": "T04_duplicates", "compression": "T06_compression", "tampering": "T07_tampering",
             "coverage": "T11_coverage"}


# ---------------------------------------------------------------------------
# Test 2: metadata
# ---------------------------------------------------------------------------
@_timed
def test_metadata(pr: ProbeResult, verified_recording_start: str = "") -> TestResult:
    if not pr.ok:
        return TestResult("T02_metadata", INCONCLUSIVE, pr.error)
    v = pr.video
    c = pr.container
    meta = c.get("metadata", {})
    stream_meta = {k: v2 for s in c.get("streams", []) for k, v2 in s.get("metadata", {}).items()}
    duration = c.get("container_duration_s") or v.declared_duration
    metrics = {
        "file_name": pr.file["file_name"], "file_size_bytes": pr.file["size_bytes"], "format": c.get("format"),
        "video_codec": v.codec, "resolution": f"{v.info.get('width')}x{v.info.get('height')}",
        "average_frame_rate": v.info.get("average_rate"), "duration_s": duration,
        "video_packets": int(len(v.pts)), "pixel_format": v.info.get("pix_fmt"), "profile": v.info.get("profile"),
        "audio": ({"codec": pr.audio.codec, "sample_rate": pr.audio.info.get("sample_rate"),
                   "channels": pr.audio.info.get("channels")} if pr.audio else None),
        "container_metadata": meta, "stream_metadata": stream_meta,
        "reported_creation_time": meta.get("creation_time") or stream_meta.get("creation_time") or "",
        "encoder_tag": meta.get("encoder") or stream_meta.get("encoder") or "",
        "filesystem_modified": pr.file["fs_modified"],
        "verified_recording_start": verified_recording_start or "not provided",
    }
    findings: List[Finding] = []
    enc = metrics["encoder_tag"]
    if enc:
        findings.append(Finding("T02_metadata", "ENCODER_TAG", INFO,
                                f"File reports encoder '{enc}'. Software encoders (e.g. FFmpeg 'Lavf', messaging apps) "
                                "indicate the file was exported, converted or forwarded; that is common and not itself "
                                "evidence of tampering."))
    if not metrics["reported_creation_time"]:
        findings.append(Finding("T02_metadata", "NO_CREATION_TIME", INFO,
                                "The file carries no creation time. Recording time must come from the evidence log "
                                "(verified recording start), not from file metadata."))
    summary = (f"{metrics['format']} / {v.codec} {metrics['resolution']}, "
               f"{(duration or 0):.1f} s, {'with' if pr.audio else 'no'} audio. Metadata is as reported by the file "
               "and is not verified recording time.")
    return TestResult("T02_metadata", COMPLETED, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 5: timestamps
# ---------------------------------------------------------------------------
def _nominal_interval(pts_sorted: np.ndarray) -> float:
    d = np.diff(pts_sorted)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.0


@_timed
def test_timestamps(pr: ProbeResult) -> TestResult:
    if not pr.ok or pr.video is None:
        return TestResult("T05_timestamps", INCONCLUSIVE, pr.error or "No video stream.")
    v = pr.video
    pts = presentation_intervals(v)
    if len(pts) < 10:
        return TestResult("T05_timestamps", INCONCLUSIVE, f"Only {len(pts)} timestamped video packets; too few to assess.")
    d = np.diff(pts)
    nominal = _nominal_interval(pts)
    pos = d[d > 0]
    cov = float(np.std(pos) / np.mean(pos)) if len(pos) else 0.0
    missing_pts = int(np.isnan(v.pts).sum())
    dup_pts = int(np.sum(d == 0))
    dts = v.dts[~np.isnan(v.dts)]
    dts_back = int(np.sum(np.diff(dts) < 0)) if len(dts) > 1 else 0
    reorder = int(np.sum(np.diff(v.pts[~np.isnan(v.pts)]) < 0))

    findings: List[Finding] = []
    gap_thr = max(GAP_FACTOR * nominal, GAP_MIN_S)
    for i in np.flatnonzero(d > gap_thr):
        g = float(d[i])
        missing = max(int(round(g / nominal)) - 1, 0) if nominal else 0
        findings.append(Finding(
            "T05_timestamps", "PRESENTATION_GAP", STRONG if g >= GAP_STRONG_S else MODERATE,
            f"Presentation timestamps jump by {g:.3f} s (nominal frame interval {nominal * 1000:.1f} ms), "
            f"i.e. about {missing} frame(s) of time without frames. Consistent with deleted frames, a recording pause "
            "or packet loss.",
            t_start=float(pts[i]), t_end=float(pts[i + 1]), metric_name="gap_s", metric_value=round(g, 4),
            threshold=round(gap_thr, 4)))
    if dts_back:
        findings.append(Finding("T05_timestamps", "DECODE_ORDER_VIOLATION", STRONG,
                                f"Decode timestamps go backwards {dts_back} time(s). A correctly muxed stream never does "
                                "this; it indicates joined or corrupted streams.",
                                metric_name="dts_reversals", metric_value=dts_back, threshold=0))
    if dup_pts:
        findings.append(Finding("T05_timestamps", "DUPLICATE_PTS", MODERATE,
                                f"{dup_pts} frame(s) share a presentation timestamp with another frame.",
                                metric_name="duplicate_pts", metric_value=dup_pts, threshold=0))
    if cov > 0.15:
        findings.append(Finding("T05_timestamps", "VARIABLE_FRAME_RATE", INFO,
                                f"Frame intervals vary (coefficient of variation {cov:.2f}). Variable frame rate is normal "
                                "for phones and many CCTV encoders and is not treated as an anomaly.",
                                metric_name="interval_cov", metric_value=round(cov, 3), threshold=0.15))
    metrics = {
        "presentation_frames": int(len(pts)), "nominal_interval_ms": round(nominal * 1000, 2),
        "nominal_fps": round(1 / nominal, 3) if nominal else None, "interval_cov": round(cov, 3),
        "max_interval_ms": round(float(d.max()) * 1000, 1), "gap_threshold_ms": round(gap_thr * 1000, 1),
        "gaps": sum(1 for f in findings if f.kind == "PRESENTATION_GAP"), "dts_reversals": dts_back,
        "duplicate_pts": dup_pts, "missing_pts": missing_pts,
        "b_frame_reorderings": reorder,  # normal; shown so examiners see why decode-order PTS is not used
        "first_pts": round(float(pts[0]), 4), "last_pts": round(float(pts[-1]), 4),
    }
    n_gap = metrics["gaps"]
    summary = (f"{n_gap} presentation gap(s) above {gap_thr * 1000:.0f} ms; {dts_back} decode-order violation(s). "
               f"Nominal {metrics['nominal_fps'] or 0:.2f} fps. {reorder} B-frame reorderings (normal) were "
               "excluded by analysing presentation order.")
    return TestResult("T05_timestamps", COMPLETED, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 3: frame continuity
# ---------------------------------------------------------------------------
@_timed
def test_continuity(pr: ProbeResult, ff: Optional[FrameFeatures]) -> TestResult:
    if ff is None or len(ff) < 10:
        return TestResult("T03_continuity", INCONCLUSIVE, "Too few frames could be decoded to assess continuity.")
    n = len(ff)
    fps = 1.0 / _nominal_interval(np.sort(ff.t[~np.isnan(ff.t)])) if n > 2 else 25.0
    findings: List[Finding] = []
    same = np.zeros(n, bool)
    same[1:] = np.array([ff.digest[i] == ff.digest[i - 1] for i in range(1, n)])
    same |= np.nan_to_num(ff.motion, nan=99.0) < FROZEN_BLOCK
    moving = np.nan_to_num(ff.motion, nan=0.0) > MOTION_BLOCK
    win = max(int(fps * 2), 4)
    frozen_total = 0
    for a, b in _runs(same):
        start = max(a - 1, 0)               # first frame of the identical run
        dur = (ff.t[b] - ff.t[start]) if not np.isnan(ff.t[b]) else (b - start) / fps
        if dur < FREEZE_MIN_S:
            continue
        frozen_total += b - start + 1
        before = moving[max(0, start - win):start]
        after = moving[b + 1:b + 1 + win]
        motion_context = (before.mean() if len(before) else 0) > 0.3 and (after.mean() if len(after) else 0) > 0.3
        if motion_context:
            findings.append(Finding(
                "T03_continuity", "FROZEN_SEGMENT_IN_MOTION", STRONG if dur >= FREEZE_STRONG_S else MODERATE,
                f"The picture does not change for {dur:.2f} s while the scene is moving immediately before and after. "
                "Consistent with a frozen/duplicated frame inserted to cover a gap.",
                t_start=float(ff.t[start]), t_end=float(ff.t[b]), frame_start=int(start), frame_end=int(b),
                metric_name="frozen_s", metric_value=round(float(dur), 3), threshold=FREEZE_MIN_S))
        else:
            findings.append(Finding(
                "T03_continuity", "STATIC_PERIOD", INFO,
                f"No pixel change for {dur:.2f} s in a scene that is also still around it (normal for static CCTV).",
                t_start=float(ff.t[start]), t_end=float(ff.t[b]), frame_start=int(start), frame_end=int(b),
                metric_name="static_s", metric_value=round(float(dur), 3)))
    packets = len(pr.video.pts) if pr.ok and pr.video is not None else None
    metrics = {"decoded_frames": n, "video_packets": packets, "decode_errors": ff.decode_errors,
               "truncated": ff.truncated, "identical_consecutive_frames": int(same.sum()),
               "frozen_frames_examined": frozen_total, "moving_frame_share": round(float(moving.mean()), 3)}
    if packets and n < packets * 0.98 and not ff.truncated:
        findings.append(Finding("T03_continuity", "UNDECODABLE_FRAMES", MODERATE,
                                f"Only {n} of {packets} video packets decoded to frames. Damaged or incomplete data.",
                                metric_name="decoded_share", metric_value=round(n / packets, 3), threshold=0.98))
    status = INCONCLUSIVE if ff.truncated else COMPLETED
    suspicious = sum(1 for f in findings if f.strength in (MODERATE, STRONG))
    summary = (f"{n} frames decoded; {suspicious} suspicious continuity finding(s)."
               + (" Only the first part of a very long file was examined." if ff.truncated else ""))
    return TestResult("T03_continuity", status, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 4: duplicate frames and repeated sequences
# ---------------------------------------------------------------------------
def _popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)




@_timed
def test_duplicates(ff: Optional[FrameFeatures]) -> TestResult:
    if ff is None or len(ff) < SEQ_MIN_FRAMES * 2:
        return TestResult("T04_duplicates", INCONCLUSIVE, "Too few frames to search for repeated sequences.")
    n = len(ff)
    fps = 1.0 / _nominal_interval(np.sort(ff.t[~np.isnan(ff.t)]))
    moving = np.nan_to_num(ff.motion, nan=0.0) > MOTION_BLOCK
    dh = ff.dhash.astype(np.uint64)
    # Locality-sensitive candidate search: with <= 7 differing bits, at least one of
    # eight 8-bit chunks is identical (pigeonhole), so bucketing by chunk finds all pairs.
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i in np.flatnonzero(moving):
        h = int(dh[i])
        for c in range(8):
            buckets[(c, (h >> (8 * c)) & 0xFF)].append(int(i))
    pairs = set()
    skipped_buckets = 0
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        if len(idxs) > 3000:         # huge buckets = low-texture frames; not informative
            skipped_buckets += 1
            continue
        arr = np.asarray(idxs)
        for k, i in enumerate(arr[1:], 1):
            prev = arr[:k]
            far = prev[i - prev >= SEQ_MIN_FRAMES]
            if len(far) == 0:
                continue
            close = far[_popcount(dh[far] ^ dh[i]) <= SEQ_HAMMING]
            for j in close:
                pairs.add((int(i), int(j)))
    # Same pair can come from several buckets; group into diagonals: (i, j), (i+1, j+1) = one copied run.
    by_offset: Dict[int, List[int]] = defaultdict(list)
    for i, j in pairs:
        by_offset[i - j].append(i)
    findings: List[Finding] = []
    used = set()
    for off, starts in by_offset.items():
        s = np.unique(starts)
        mask = np.zeros(n, bool)
        mask[s] = True
        for a, b in _runs(mask):
            length = b - a + 1
            dur = length / fps
            if length < SEQ_MIN_FRAMES or dur < SEQ_MIN_S or (a, off) in used:
                continue
            # A copied segment cannot overlap its own source; overlapping "repeats" are slow motion.
            if off < length:
                continue
            # Pixel-level confirmation on micro-thumbnails.
            pair = float(np.median([_block_max_diff(ff.thumb[k], ff.thumb[k - off]) for k in range(a, b + 1)]))
            motion = float(np.median([_block_max_diff(ff.thumb[k], ff.thumb[k - 1]) for k in range(a + 1, b + 1)]))
            if motion < SEQ_RUN_MOTION or pair > max(SEQ_MATCH_ABS, SEQ_MATCH_RATIO * motion):
                continue
            if any(abs(a - ua) < length and uo == off for ua, uo in used):
                continue
            used.add((a, off))
            src_a, src_b = a - off, b - off
            findings.append(Finding(
                "T04_duplicates", "REPEATED_SEQUENCE", STRONG if dur >= SEQ_STRONG_S else MODERATE,
                f"Frames {a}-{b} ({dur:.2f} s of moving scene) repeat frames {src_a}-{src_b} from "
                f"{ff.t[src_a]:.2f} s (median block difference {pair:.1f} vs {motion:.1f} between consecutive frames). "
                "Live cameras do not repeat motion exactly; consistent with a copied segment.",
                t_start=float(ff.t[a]), t_end=float(ff.t[b]), frame_start=int(a), frame_end=int(b),
                metric_name="repeated_s", metric_value=round(float(dur), 3), threshold=SEQ_MIN_S))
    exact_dupes = sum(1 for i in range(1, n) if ff.digest[i] == ff.digest[i - 1])
    metrics = {"frames": n, "moving_frames": int(moving.sum()), "exact_consecutive_duplicates": exact_dupes,
               "candidate_pairs": len(pairs), "repeated_sequences": len(findings),
               "low_texture_buckets_skipped": skipped_buckets,
               "method": f"64-bit difference hash (<= {SEQ_HAMMING} bits) candidates on moving frames, "
                         f">= {SEQ_MIN_FRAMES} frames and >= {SEQ_MIN_S} s, non-overlapping, confirmed on 32x18 "
                         f"thumbnails (copy difference <= max({SEQ_MATCH_ABS}, {SEQ_MATCH_RATIO} x motion))"}
    summary = (f"{len(findings)} repeated sequence(s) of moving frames; {exact_dupes} identical consecutive frame(s) "
               "(identical frames in still scenes are normal and not flagged here).")
    return TestResult("T04_duplicates", COMPLETED, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 6: compression and encoding
# ---------------------------------------------------------------------------
@_timed
def test_compression(pr: ProbeResult) -> TestResult:
    if not pr.ok or pr.video is None:
        return TestResult("T06_compression", INCONCLUSIVE, pr.error or "No video stream.")
    v = pr.video
    order = np.argsort(np.nan_to_num(v.pts, nan=np.inf))
    pts = v.pts[order]
    key = v.keyframe[order]
    size = v.size[order]
    valid = ~np.isnan(pts)
    pts, key, size = pts[valid], key[valid], size[valid]
    kf = np.flatnonzero(key)
    findings: List[Finding] = []
    gop = np.diff(kf)
    regular_gop = None
    irregular_keyframes: List[int] = []
    if len(gop) >= 2:
        vals, counts = np.unique(gop, return_counts=True)
        regular_gop = int(vals[np.argmax(counts)])
        share = counts.max() / len(gop)
        if share >= 0.6:   # a fixed GOP cadence exists; off-cadence keyframes are notable
            for k in range(1, len(kf)):
                if abs(gop[k - 1] - regular_gop) > 1 and k < len(kf) - 1:
                    irregular_keyframes.append(int(kf[k]))
    for idx in irregular_keyframes:
        findings.append(Finding("T06_compression", "OFF_CADENCE_KEYFRAME", WEAK,
                                f"Keyframe at {pts[idx]:.2f} s breaks the regular {regular_gop}-frame keyframe cadence. "
                                "Encoders also insert keyframes at scene changes, so this only matters when it coincides "
                                "with other indicators.",
                                t_start=float(pts[idx]), t_end=float(pts[idx]), frame_start=int(idx), frame_end=int(idx),
                                metric_name="gop_frames", metric_value=float(regular_gop)))
    # Bitrate regime change: median non-key frame size before vs after each point (window 3 s).
    nonkey = np.where(~key, size, np.nan)
    fps = 1.0 / _nominal_interval(pts) if len(pts) > 2 else 25.0
    w = int(max(fps * 3, 15))
    shifts = []
    if len(nonkey) > 3 * w:
        for i in range(w, len(nonkey) - w, max(w // 3, 1)):
            a, b = np.nanmedian(nonkey[i - w:i]), np.nanmedian(nonkey[i:i + w])
            if a > 0 and b > 0:
                r = max(a, b) / min(a, b)
                if r > SIZE_SHIFT_RATIO:
                    shifts.append((i, r))
    merged = []
    for i, r in shifts:
        if merged and i - merged[-1][0] < w:
            if r > merged[-1][1]:
                merged[-1] = (i, r)
        else:
            merged.append((i, r))
    for i, r in merged:
        findings.append(Finding("T06_compression", "ENCODING_REGIME_CHANGE", MODERATE,
                                f"Typical compressed frame size changes {r:.1f}x around {pts[i]:.2f} s. Can result from "
                                "joining footage encoded differently, but also from large scene changes.",
                                t_start=float(pts[i]), t_end=float(pts[i]), metric_name="size_ratio",
                                metric_value=round(float(r), 2), threshold=SIZE_SHIFT_RATIO))
    enc = (pr.container.get("metadata") or {}).get("encoder", "")
    metrics = {"codec": v.codec, "keyframes": int(len(kf)), "regular_gop_frames": regular_gop,
               "off_cadence_keyframes": len(irregular_keyframes),
               "mean_frame_kb": round(float(np.mean(size)) / 1024, 2) if len(size) else None,
               "bitrate_kbps": round((size.sum() * 8 / 1000) / max(pts[-1] - pts[0], 1e-6), 1) if len(pts) > 1 else None,
               "encoding_regime_changes": len(merged), "encoder_tag": enc,
               "single_codec": True}
    summary = (f"{v.codec}, {len(kf)} keyframe(s), GOP {regular_gop or 'irregular'}; {len(merged)} encoding regime "
               f"change(s); {len(irregular_keyframes)} off-cadence keyframe(s). Re-encoding alone is not treated as "
               "tampering.")
    return TestResult("T06_compression", COMPLETED, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 7: combined tampering indicators
# ---------------------------------------------------------------------------
def _find_continuity_discontinuities(
    ff: FrameFeatures,
    cut_mask: np.ndarray,
    mad: np.ndarray,
    hd: np.ndarray,
) -> Tuple[List[int], np.ndarray]:
    """Detect isolated single-transition jumps (e.g. re-encoded frame deletions) within one scene.

    Uses illumination-demeaned 32x18 thumbnails so global lighting shifts stay near 1x,
    and requires an isolated spike above both adjacent intervals across spatial contrast,
    block-max motion, and histogram distance simultaneously.
    """
    n = len(ff)
    if n < 6 or ff.thumb is None or len(ff.thumb) != n:
        return [], np.zeros(n, dtype=float)
    mot = np.nan_to_num(ff.motion, nan=0.0)
    th = ff.thumb.astype(np.float32)
    th_n = th - th.mean(axis=(1, 2), keepdims=True)
    nm = np.zeros(n, dtype=float)
    nm[1:] = np.abs(th_n[1:] - th_n[:-1]).mean(axis=(1, 2))
    nb_mot = np.zeros(n, dtype=float)
    hits: List[int] = []
    z = np.nan_to_num(_robust_z(mad), nan=0.0)
    for k in range(2, n - 1):
        if cut_mask[k] or cut_mask[k - 1] or cut_mask[k + 1]:
            continue
        tier1 = (
            mad[k] >= CONT_MAD_FLOOR
            and hd[k] >= CONT_HIST_FLOOR
            and mot[k] >= CONT_MOTION_FLOOR
        )
        # Wide-shot CCTV can have localized motion discontinuities with smaller
        # full-frame histogram delta; catch strong local surges cleanly.
        tier2 = (
            mad[k] >= 2.8
            and hd[k] >= 0.018
            and mot[k] >= 6.5
            and z[k] >= 10.0
        )
        if not (tier1 or tier2):
            continue
        if (nm[k] / max(mad[k], 1e-6)) < CONT_SPATIAL_SHARE:
            continue
        nb_nm = nm[k] / max(nm[k - 1], nm[k + 1], 0.4)
        nb_hd = hd[k] / max(hd[k - 1], hd[k + 1], 0.005)
        nb_mot[k] = mot[k] / max(mot[k - 1], mot[k + 1], 1.0)
        if tier1:
            if nb_nm < CONT_NB_NORM_MAD or nb_hd < CONT_NB_HIST or nb_mot[k] < CONT_NB_MOTION:
                continue
        else:
            if nb_nm < 5.0 or nb_hd < 3.8 or nb_mot[k] < 6.0:
                continue
        wh = np.concatenate([hd[max(1, k - CONT_WIN):max(1, k - 1)], hd[min(n, k + 2):min(n, k + CONT_WIN + 1)]])
        mh = float(np.median(wh)) if len(wh) else 0.0
        sh = float(np.median(np.abs(wh - mh)) * 1.4826) if len(wh) else 0.0
        loc_hd = (hd[k] - mh) / max(sh, 0.002)
        if loc_hd >= (CONT_LOCAL_HIST_Z if tier1 else 7.5):
            hits.append(k)
    return hits, nb_mot


@_timed
def test_tampering(ff: Optional[FrameFeatures], others: List[TestResult]) -> TestResult:
    if ff is None or len(ff) < 10:
        return TestResult("T07_tampering", INCONCLUSIVE, "Frame analysis unavailable; indicators could not be combined.")
    n = len(ff)
    fps = 1.0 / _nominal_interval(np.sort(ff.t[~np.isnan(ff.t)]))
    hd = np.nan_to_num(ff.hist_dist, nan=0.0)
    mad = np.nan_to_num(ff.mad, nan=0.0)
    z = np.nan_to_num(_robust_z(mad), nan=0.0)
    ham = np.zeros(n)
    ham[1:] = _popcount(ff.dhash[1:] ^ ff.dhash[:-1])
    orig_cut = (hd > CUT_HIST) & (mad > CUT_MAD) & (ham > CUT_DHASH) & (z > CUT_ROBUST_Z)
    struct_cut = (mad > CUT_MAD * 1.5) & (ham > CUT_DHASH) & (z > CUT_ROBUST_Z) & (hd > 0.12)
    cut = orig_cut | struct_cut
    cut_idx = list(np.flatnonzero(cut))
    disc_idx, nb_mot = _find_continuity_discontinuities(ff, cut, mad, hd)

    other_findings = [f for r in others for f in r.findings if f.strength != INFO]
    tol = max(3.0 / fps, 0.15)
    findings: List[Finding] = []
    for i in cut_idx:
        t = float(ff.t[i])
        support = [f for f in other_findings
                   if f.t_start is not None and (f.t_start - tol) <= t <= ((f.t_end or f.t_start) + tol)]
        kinds = sorted({f.kind for f in support})
        if support:
            findings.append(Finding(
                "T07_tampering", "SPLICE_INDICATOR", STRONG,
                f"Abrupt change of picture at {t:.2f} s coincides with: {', '.join(kinds)}. Independent indicators at "
                "the same moment are consistent with an edit point (cut, insertion or deletion).",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i), metric_name="hist_distance",
                metric_value=round(float(hd[i]), 3), threshold=CUT_HIST))
        else:
            findings.append(Finding(
                "T07_tampering", "ABRUPT_SCENE_CHANGE", MODERATE,
                f"The picture changes abruptly at {t:.2f} s (histogram distance {hd[i]:.2f}, {int(ham[i])}/64 structural "
                "bits changed) with no other indicator at that moment. A fixed CCTV camera should not cut; for handheld "
                "or exported footage this can be ordinary.",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i), metric_name="hist_distance",
                metric_value=round(float(hd[i]), 3), threshold=CUT_HIST))
    for i in disc_idx:
        t = float(ff.t[i])
        support = [f for f in other_findings
                   if f.t_start is not None and (f.t_start - tol) <= t <= ((f.t_end or f.t_start) + tol)]
        kinds = sorted({f.kind for f in support})
        if support:
            findings.append(Finding(
                "T07_tampering", "SPLICE_INDICATOR", STRONG,
                f"Isolated frame-continuity discontinuity at {t:.2f} s coincides with: {', '.join(kinds)}. "
                "Consistent with an edit point or deleted segment.",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="neighbor_motion_ratio", metric_value=round(float(nb_mot[i]), 2), threshold=CONT_NB_MOTION))
        else:
            findings.append(Finding(
                "T07_tampering", "CONTINUITY_DISCONTINUITY", STRONG,
                f"Isolated within-scene motion/contrast jump at {t:.2f} s ({nb_mot[i]:.2f}x adjacent transitions; "
                f"hist {hd[i]:.3f}) with continuous timestamps. Normal continuous footage does not jump across "
                "all three signals in a single interval; consistent with re-encoded frame removal, not proof alone.",
                t_start=t, t_end=t, frame_start=int(i), frame_end=int(i),
                metric_name="neighbor_motion_ratio", metric_value=round(float(nb_mot[i]), 2), threshold=CONT_NB_MOTION))
    # Inserted segment: two abrupt changes within INSERT_MAX_S where the picture after the second
    # change matches the picture before the first, i.e. the original scene resumes (A | B | A).
    for k, i in enumerate(cut_idx):
        for j in cut_idx[k + 1:]:
            span = float(ff.t[j] - ff.t[i])
            if span > INSERT_MAX_S:
                break
            resume = _block_max_diff(ff.thumb[i - 1], ff.thumb[j])
            jump_in = _block_max_diff(ff.thumb[i - 1], ff.thumb[i])
            if resume < max(SEQ_MATCH_ABS * 4, 0.3 * jump_in):
                findings.append(Finding(
                    "T07_tampering", "INSERTED_SEGMENT", STRONG,
                    f"The picture changes abruptly at {ff.t[i]:.2f} s and again at {ff.t[j]:.2f} s, after which the "
                    f"original scene resumes (difference {resume:.1f} vs {jump_in:.1f} at the first change). "
                    f"Consistent with {span:.2f} s of other material inserted into the recording.",
                    t_start=float(ff.t[i]), t_end=float(ff.t[j]), frame_start=int(i), frame_end=int(j),
                    metric_name="resume_difference", metric_value=round(resume, 2),
                    threshold=round(max(SEQ_MATCH_ABS * 4, 0.3 * jump_in), 2)))
    # Strong findings from independent tests close together also corroborate each other.
    strong_others = sorted([f for f in other_findings if f.strength == STRONG and f.t_start is not None],
                           key=lambda f: f.t_start)
    for a, b in zip(strong_others, strong_others[1:]):
        if a.test_key != b.test_key and (b.t_start - (a.t_end or a.t_start)) <= 1.0:
            findings.append(Finding(
                "T07_tampering", "CORROBORATED_INDICATORS", STRONG,
                f"{a.kind} ({a.test_key}) and {b.kind} ({b.test_key}) occur within 1 s of each other at "
                f"{a.t_start:.2f} s.", t_start=a.t_start, t_end=b.t_end or b.t_start))
    metrics = {"abrupt_changes": len(cut_idx), "continuity_discontinuities": len(disc_idx),
               "splice_indicators": sum(1 for f in findings if f.kind == "SPLICE_INDICATOR"),
               "corroborated_pairs": sum(1 for f in findings if f.kind == "CORROBORATED_INDICATORS"),
               "criteria": f"hist>{CUT_HIST}, luma>{CUT_MAD}, structure>{CUT_DHASH}/64 bits, robust z>{CUT_ROBUST_Z}; "
                           f"continuity nb_norm>={CONT_NB_NORM_MAD}, nb_hist>={CONT_NB_HIST}, nb_mot>={CONT_NB_MOTION}"}
    summary = (f"{metrics['abrupt_changes']} abrupt scene change(s), {metrics['continuity_discontinuities']} "
               f"within-scene discontinuity jump(s), {metrics['splice_indicators']} coinciding with other "
               "indicators. Indicators suggest where to look; no algorithm detects every manipulation.")
    return TestResult("T07_tampering", COMPLETED, summary, metrics, findings)


# ---------------------------------------------------------------------------
# Test 11: coverage within the recording
# ---------------------------------------------------------------------------
@_timed
def test_coverage(ff: Optional[FrameFeatures], timestamps: TestResult) -> TestResult:
    if ff is None or len(ff) < 10:
        return TestResult("T11_coverage", INCONCLUSIVE, "Frame analysis unavailable.")
    fps = 1.0 / _nominal_interval(np.sort(ff.t[~np.isnan(ff.t)]))
    blank = (ff.edge_density < OBSTRUCT_EDGE) & (ff.luma_std < OBSTRUCT_STD)
    findings: List[Finding] = []
    blank_s = 0.0
    for a, b in _runs(blank):
        dur = float(ff.t[b] - ff.t[a]) + 1 / fps
        if dur < OBSTRUCT_MIN_S:
            continue
        blank_s += dur
        findings.append(Finding(
            "T11_coverage", "VIEW_OBSTRUCTED_OR_BLANK", MODERATE,
            f"For {dur:.1f} s the image is almost uniform (mean luminance {ff.luma[a:b + 1].mean():.0f}, edges "
            f"{ff.edge_density[a:b + 1].mean() * 100:.2f} %). Consistent with a covered, sprayed or failed camera, or a "
            "blank inserted segment. Events during this time are not recorded.",
            t_start=float(ff.t[a]), t_end=float(ff.t[b]), frame_start=int(a), frame_end=int(b),
            metric_name="edge_density", metric_value=round(float(ff.edge_density[a:b + 1].mean()), 5),
            threshold=OBSTRUCT_EDGE))
    gaps = [f for f in timestamps.findings if f.kind == "PRESENTATION_GAP"]
    gap_s = sum((f.t_end or 0) - (f.t_start or 0) for f in gaps)
    duration = float(np.nanmax(ff.t) - np.nanmin(ff.t)) if len(ff) else 0.0
    metrics = {"recorded_span_s": round(duration, 2), "missing_time_s": round(gap_s, 2),
               "obstructed_or_blank_s": round(blank_s, 2),
               "effective_coverage_s": round(max(duration - gap_s - blank_s, 0), 2)}
    summary = (f"{metrics['missing_time_s']} s without frames (timestamp gaps) and {metrics['obstructed_or_blank_s']} s "
               "of blank/obstructed view. Footage that does not exist is never reconstructed.")
    return TestResult("T11_coverage", COMPLETED, summary, metrics, findings)
