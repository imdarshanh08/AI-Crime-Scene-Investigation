"""find_v2 shared scorer: every backend's ranked-results JSON -> results_scored.json + REPORT.md tables.

numpy only (runs in the project venv or the CLIP venv); imports no project module. Inputs (whatever exists in
outputs/benchmarks/find_v2): results_find_yolov8n.json (T1 + T2), results_clip_eval.json (T1 + T3),
results_reid_project.json (T3).

REPORT.md is regenerated from the scored numbers; the hand-written block between
``<!-- MANUAL:BEGIN -->`` and ``<!-- MANUAL:END -->`` is preserved across runs.

Usage:  .venv/Scripts/python.exe -m evaluation.find_benchmark.v2.score
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS
from evaluation.find_benchmark.v2 import common as C
from evaluation.find_benchmark.v2 import metrics as M

SCORER_VERSION = "2.0.0"
METRIC_KEYS = ("AP", "P@1", "P@5", "P@10", "R@5", "R@10", "RR", "FP@5", "FP@10")
CONTAMINATION = (
    "**CONTAMINATION WARNING.** coco128 is the first 128 images of COCO **train2017**, which YOLOv8n was "
    "**trained on**: every YOLO/FIND number on coco128 (original and degraded copies) is optimistic and is NOT an "
    "estimate of performance on unseen footage. CLIP (OpenAI WIT-400M) and SigLIP (WebLI) were trained on web "
    "image-text data that may also contain COCO/Flickr images. The OSNet weights were trained on MSMT17, not "
    "Market-1501, so its Market-1501 result is a cross-domain test; CLIP/SigLIP were never trained for re-ID. "
    "Degraded conditions are synthetic degradations of real images, not real low-light/compressed CCTV.")


# ------------------------------------------------------------------------------------------------
# Ground-truth helpers
# ------------------------------------------------------------------------------------------------

def positives(gt_images: Dict[str, Any], classes: Sequence[str]) -> set:
    cs = set(classes)
    return {iid for iid, g in gt_images.items() if cs & set(g["classes"])}


def target_attributes(g: Dict[str, Any], classes: Sequence[str]) -> Dict[str, str]:
    """Image-level labels for one positive: size of the LARGEST target instance, occlusion proxy of the
    LEAST-covered target instance (the easiest instance to find), and the image's clutter bucket."""
    objs = [o for o in g["objects"] if o["class"] in set(classes)]
    largest = max(objs, key=lambda o: o["area_px"])
    clearest = min(objs, key=lambda o: o["occlusion_proxy"])
    return {"size": largest["size_bucket"], "occlusion": clearest["occlusion_bucket"], "clutter": g["clutter_bucket"]}


def group_of(cls: str) -> Optional[str]:
    for name, members in C.DISTRACTOR_GROUPS.items():
        if cls in members:
            return name
    return None


# ------------------------------------------------------------------------------------------------
# T1 scoring
# ------------------------------------------------------------------------------------------------

def score_t1_query(ranked: List[str], q: Dict[str, Any], gt_images: Dict[str, Any]) -> Dict[str, Any]:
    pos = positives(gt_images, q["intended_classes"])
    m = M.retrieval_metrics(ranked, pos)
    out: Dict[str, Any] = {"metrics": m, "n_positive": len(pos)}
    if not pos:
        out["top5_classes"] = [gt_images[i]["classes"] for i in ranked[:5]]
        return out
    attrs = {i: target_attributes(gt_images[i], q["intended_classes"]) for i in pos}
    out["pair_ranks"] = {i: M.rank_of(ranked, i, ignore=pos - {i}) for i in pos}   # rank among negatives + itself
    out["pair_attrs"] = attrs
    buckets: Dict[str, Dict[str, Any]] = {}
    for key in ("size", "occlusion", "clutter"):
        for b in sorted({a[key] for a in attrs.values()}):
            pb = {i for i in pos if attrs[i][key] == b}
            buckets.setdefault(key, {})[b] = M.retrieval_metrics(ranked, pb, ignore=pos - pb)
    out["buckets"] = buckets
    grp = group_of(q["intended_classes"][0])
    if grp:
        sib = set(C.DISTRACTOR_GROUPS[grp]) - set(q["intended_classes"])
        sib_imgs = {i for i, g in gt_images.items() if sib & set(g["classes"]) and i not in pos}
        others = set(gt_images) - pos - sib_imgs
        out["group"] = {"name": grp, "sibling_images": len(sib_imgs),
                        "sibling_FP@10": sum(1 for i in ranked[:10] if i in sib_imgs),
                        "within_group": M.retrieval_metrics(ranked, pos, ignore=others) if sib_imgs else None}
    return out


def _mean_cells(rows: List[Dict[str, Any]], unit: str) -> Dict[str, Any]:
    return {k: M.cell([r["metrics"][k] for r in rows], unit) for k in METRIC_KEYS}


def score_t1_backend(rankings: Dict[str, Dict[str, List[List[Any]]]], queries: List[Dict[str, Any]],
                     gt_images: Dict[str, Any]) -> Dict[str, Any]:
    gallery = sorted(gt_images)
    out: Dict[str, Any] = {}
    for cond, per_q in rankings.items():
        rows: Dict[str, Dict[str, Any]] = {}
        for q in queries:
            ranked = [r[0] for r in per_q.get(q["query_id"], [])]
            rows[q["query_id"]] = {**score_t1_query(ranked, q, gt_images), "kind": q["kind"], "text": q["text"],
                                   "intended": q["intended_classes"]}
        cls_rows = [r for r in rows.values() if r["kind"] == "class"]
        phr_rows = [r for r in rows.values() if r["kind"] == "phrasing"]
        c: Dict[str, Any] = {
            "class_queries": _mean_cells(cls_rows, "class queries"),
            "phrasing_queries": _mean_cells(phr_rows, "phrasing queries"),
            "per_query": {qid: {"text": r["text"], "kind": r["kind"], "n_positive": r["n_positive"],
                                **{k: r["metrics"][k] for k in METRIC_KEYS},
                                "n_returned": r["metrics"]["n_returned"]} for qid, r in rows.items()},
        }
        per_class = {}
        for q in queries:
            if q["kind"] != "class":
                continue
            r = rows[q["query_id"]]
            ranked = [x[0] for x in per_q.get(q["query_id"], [])]
            per_class[q["text"]] = {**{k: r["metrics"][k] for k in METRIC_KEYS}, "n_positive": r["n_positive"],
                                    "AP_ci95_gallery_bootstrap": M.ap_bootstrap_ci(
                                        ranked, positives(gt_images, q["intended_classes"]), gallery),
                                    "insufficient": r["n_positive"] < M.INSUFFICIENT_N}
        c["per_class"] = per_class
        for key in ("size", "occlusion", "clutter"):
            agg: Dict[str, Any] = {}
            for b in sorted({b for r in cls_rows for b in r.get("buckets", {}).get(key, {})}):
                aps = [r["buckets"][key][b]["AP"] for r in cls_rows if b in r.get("buckets", {}).get(key, {})]
                hits10, hits1 = [], []
                for r in cls_rows:
                    for i, a in r.get("pair_attrs", {}).items():
                        if a[key] == b:
                            rk = r["pair_ranks"][i]
                            hits10.append(int(rk is not None and rk <= 10))
                            hits1.append(int(rk is not None and rk <= 1))
                agg[b] = {"AP_mean_over_queries": M.cell(aps, "class queries with a positive in this bucket"),
                          "pair_hit@10": M.ratio_cell(hits10, "(query, positive image) pairs"),
                          "pair_hit@1": M.ratio_cell(hits1, "(query, positive image) pairs")}
            c[f"by_{key}"] = agg
        groups: Dict[str, Any] = {}
        for gname in C.DISTRACTOR_GROUPS:
            g_rows = [r for r in cls_rows if r.get("group", {}).get("name") == gname]
            if not g_rows:
                continue
            groups[gname] = {
                "queries": [r["text"] for r in g_rows],
                "AP": M.cell([r["metrics"]["AP"] for r in g_rows], "class queries in group"),
                "within_group_AP": M.cell([r["group"]["within_group"]["AP"] for r in g_rows
                                           if r["group"]["within_group"]], "class queries in group"),
                "sibling_FP@10": M.cell([r["group"]["sibling_FP@10"] for r in g_rows], "class queries in group"),
                "FP@10": M.cell([r["metrics"]["FP@10"] for r in g_rows], "class queries in group"),
                "note": "within_group_AP ranks positives only against images that contain a sibling class (and not "
                        "the target); sibling_FP@10 counts such images in the top 10."}
        c["by_distractor_group"] = groups
        c["negative_controls"] = {r["text"]: {"n_returned": r["metrics"]["n_returned"],
                                              "top5_image_classes": r.get("top5_classes")}
                                  for r in rows.values() if r["kind"] == "negative_control"}
        c["_rows"] = rows
        out[cond] = c
    return out


def paired_delta(a: Dict[str, Any], b: Dict[str, Any], metric: str, kind: str) -> Dict[str, Any]:
    """Mean of (a - b) over the same queries, with bootstrap CI over queries."""
    diffs = []
    for qid, ra in a["_rows"].items():
        rb = b["_rows"].get(qid)
        if rb is None or ra["kind"] != kind:
            continue
        va, vb = ra["metrics"][metric], rb["metrics"][metric]
        if va is not None and vb is not None:
            diffs.append(va - vb)
    return M.cell(diffs, f"paired {kind} queries")


# ------------------------------------------------------------------------------------------------
# T2 scoring
# ------------------------------------------------------------------------------------------------

def score_t2(detections: Dict[str, Dict[str, List[List[Any]]]], gt_images: Dict[str, Any],
             iou_threshold: float = 0.5) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cond, per_img in detections.items():
        gt_rows, pred_rows, per_image = [], [], []
        for iid, g in gt_images.items():
            preds = per_img.get(iid, [])
            tp = fp = fn = 0
            for cls in sorted({o["class"] for o in g["objects"]} | {p[0] for p in preds}):
                gts = [o for o in g["objects"] if o["class"] == cls]
                ps = [p for p in preds if p[0] == cls]
                gm, pm = M.match_detections([o["bbox"] for o in gts], [p[2:6] for p in ps], iou_threshold)
                for o, hit in zip(gts, gm):
                    gt_rows.append({"class": cls, "size": o["size_bucket"], "occlusion": o["occlusion_bucket"],
                                    "clutter": g["clutter_bucket"], "hit": hit})
                for p, hit in zip(ps, pm):
                    area = (p[4] - p[2]) * (p[5] - p[3])
                    pred_rows.append({"class": cls, "size": C.size_bucket(area), "hit": hit, "conf": p[1]})
                tp += sum(pm)
                fp += len(pm) - sum(pm)
                fn += len(gm) - sum(gm)
            per_image.append((tp, fp, fn))
        arr = np.asarray(per_image, dtype=np.float64)
        rng = np.random.default_rng(M.BOOT_SEED)
        idx = rng.integers(0, len(arr), size=(M.N_BOOT, len(arr)))
        sums = arr[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            bp = sums[:, 0] / (sums[:, 0] + sums[:, 1])
            br = sums[:, 0] / (sums[:, 0] + sums[:, 2])
        tot = arr.sum(axis=0)

        def _q(v):
            v = v[~np.isnan(v)]
            return [round(float(x), 4) for x in np.quantile(v, [0.025, 0.975])] if v.size > 1 else None

        c: Dict[str, Any] = {"overall": {
            "tp": int(tot[0]), "fp": int(tot[1]), "fn": int(tot[2]),
            "precision": round(float(tot[0] / (tot[0] + tot[1])), 4) if tot[0] + tot[1] else None,
            "recall": round(float(tot[0] / (tot[0] + tot[2])), 4) if tot[0] + tot[2] else None,
            "precision_ci95": _q(bp), "recall_ci95": _q(br), "n_images": len(arr),
            "ci_note": "image-level cluster bootstrap"}}
        for key in ("class", "size", "occlusion", "clutter"):
            rec = {}
            for b in sorted({r[key] for r in gt_rows}):
                rec[b] = M.ratio_cell([r["hit"] for r in gt_rows if r[key] == b], "ground-truth objects")
            c[f"recall_by_{key}"] = rec
        for key in ("class", "size"):
            prec = {}
            for b in sorted({r[key] for r in pred_rows}):
                prec[b] = M.ratio_cell([r["hit"] for r in pred_rows if r[key] == b], "predictions")
            c[f"precision_by_{key}"] = prec
        c["ci_note"] = ("per-bucket CIs resample objects/predictions independently; objects in one image are not "
                        "independent, so these intervals are optimistic. Unmatched predictions on unlabelled objects "
                        "(coco128 has no crowd regions) count as FP.")
        out[cond] = c
    return out


# ------------------------------------------------------------------------------------------------
# T3 scoring
# ------------------------------------------------------------------------------------------------

def score_t3(entries: List[Dict[str, Any]], q_cams: Sequence[int], g_cams: Sequence[int]) -> Dict[str, Any]:
    gc = np.asarray(g_cams)
    per_q = [M.score_reid_entry(e, int(qc), gc) for e, qc in zip(entries, q_cams)]
    valid = [p for p in per_q if p is not None]
    return {"valid_queries": len(valid), "queries_without_positive": len(per_q) - len(valid),
            "Rank-1": M.cell([p["rank1"] for p in valid], "queries"),
            "Rank-5": M.cell([p["rank5"] for p in valid], "queries"),
            "Rank-10": M.cell([p["rank10"] for p in valid], "queries"),
            "mAP": M.cell([p["AP"] for p in valid], "queries"),
            "MRR": M.cell([p["RR"] for p in valid], "queries"),
            "_per_query": per_q}


def t3_delta(a: Dict[str, Any], b: Dict[str, Any], key: str) -> Dict[str, Any]:
    d = [pa[key] - pb[key] for pa, pb in zip(a["_per_query"], b["_per_query"]) if pa and pb]
    return M.cell(d, "paired queries")


# ------------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------------

def _strip_private(obj):
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def score_all(data_dir: Path = C.DATA_DIR) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    manifest = C.load_manifest(data_dir)
    gt = C.read_json(data_dir / "ground_truth.json")["images"]
    queries = C.read_json(data_dir / "queries.json")["queries"]
    inputs: Dict[str, Any] = {}
    for name in ("results_find_yolov8n.json", "results_clip_eval.json", "results_reid_project.json"):
        p = data_dir / name
        if p.is_file():
            inputs[name] = C.read_json(p)
            if inputs[name].get("manifest_fingerprint") != manifest["content_fingerprint_sha256"]:
                raise SystemExit(f"{name} was produced on a different dataset build; re-run that backend.")
    t1: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    fy = inputs.get("results_find_yolov8n.json")
    if fy:
        t1["find_yolov8n"] = score_t1_backend(fy["rankings"], queries, gt)
        t1["find_yolov8n_DIAGNOSTIC_rawconf"] = score_t1_backend(fy["rankings_diagnostic_rawconf"], queries, gt)
        meta["find_yolov8n"] = {k: fy[k] for k in ("settings", "device", "vram", "latency", "environment",
                                                    "isolation", "created_at")}
        meta["find_query_parse"] = fy["query_parse"]
    ce = inputs.get("results_clip_eval.json")
    t1_status = {}
    if ce:
        for name, b in ce["backends"].items():
            t1_status[name] = {k: v for k, v in b["T1"].items() if k in ("status", "reason")}
            if b["T1"]["status"] == "EXECUTED":
                t1[name] = score_t1_backend(b["T1"]["rankings"], queries, gt)
            meta[name] = {"model": b["open_clip_model"], "pretrained": b["pretrained"], "vram": b["vram"],
                          "T1_latency": b["T1"].get("latency"), "T3_latency": b.get("T3", {}).get("latency"),
                          "device": ce["device"], "precision": b["precision"]}
        meta["clip_environment"] = ce["environment"]
    deltas = {}
    if "find_yolov8n" in t1:
        for other in [k for k in t1 if k != "find_yolov8n"]:
            deltas[f"{other} - find_yolov8n"] = {
                cond: {kind: {m: paired_delta(t1[other][cond], t1["find_yolov8n"][cond], m, kind)
                              for m in ("AP", "P@1", "R@10")} for kind in ("class", "phrasing")}
                for cond in C.CONDITIONS if cond in t1[other]}
    t2 = score_t2(fy["detections"], gt) if fy else {}

    t3: Dict[str, Any] = {}
    rp = inputs.get("results_reid_project.json")
    ref_files = None
    if rp:
        ref_files = (rp["query_files"], rp["gallery_files"])
        for name, b in rp["backends"].items():
            t3[name] = score_t3(b["queries"], rp["query_cams"], rp["gallery_cams"])
            meta[f"T3_{name}"] = {k: v for k, v in b.items() if k != "queries"}
    if ce and rp:
        if (ce["query_files"], ce["gallery_files"]) != ref_files:
            raise SystemExit("CLIP and project T3 results use different query/gallery lists")
        for name, b in ce["backends"].items():
            if b.get("T3", {}).get("status") == "EXECUTED":
                t3[name] = score_t3(b["T3"]["queries"], rp["query_cams"], rp["gallery_cams"])
    t3_deltas = {}
    if "find_histogram" in t3:
        for other in [k for k in t3 if k != "find_histogram"]:
            t3_deltas[f"{other} - find_histogram"] = {k: t3_delta(t3[other], t3["find_histogram"], k)
                                                      for k in ("AP", "rank1")}
    scored = {"status": BENCHMARK_STATUS, "scorer_version": SCORER_VERSION, "scored_at": C.now_iso(),
              "contamination_warning": re.sub(r"\*\*", "", CONTAMINATION),
              "manifest_fingerprint": manifest["content_fingerprint_sha256"],
              "dataset": {"coco128_images": manifest["coco128"]["images"],
                          "coco128_excluded": manifest["coco128"]["excluded_images"],
                          "conditions": manifest["conditions"],
                          "objects": sum(g["n_objects"] for g in gt.values()),
                          "queries": {k: sum(1 for q in queries if q["kind"] == k)
                                      for k in ("class", "phrasing", "negative_control")},
                          "market1501": {k: manifest["market1501"].get(k) for k in
                                         ("queries", "gallery", "query_identities", "gallery_junk_minus1",
                                          "gallery_distractors_0000")}},
              "T1": t1, "T1_backend_status": t1_status, "T1_paired_deltas": deltas, "T2_find_yolov8n": t2,
              "T3": t3, "T3_paired_deltas": t3_deltas, "backend_meta": meta,
              "settings": {"bootstrap": f"{M.N_BOOT} resamples, percentile 95%, seed {M.BOOT_SEED}",
                           "insufficient": f"n < {M.INSUFFICIENT_N}", "iou_threshold_T2": 0.5}}
    return scored, {"queries": queries, "gt": gt, "manifest": manifest}


# ------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------

def f(c: Optional[Dict[str, Any]], digits: int = 3, show_n: bool = False) -> str:
    if not c or c.get("value") is None:
        return "n/a"
    s = f"{c['value']:.{digits}f}"
    if c.get("ci95"):
        s += f" [{c['ci95'][0]:.{digits}f}, {c['ci95'][1]:.{digits}f}]"
    if show_n:
        s += f" n={c['n']}"
    if c.get("insufficient"):
        s += " (n<10)"
    return s


def v(x, digits: int = 3) -> str:
    return "n/a" if x is None else (f"{x:.{digits}f}" if isinstance(x, float) else str(x))


T1_NAMES = {"find_yolov8n": "FIND (YOLOv8n, conf>=0.25)", "clip_vit_b32": "CLIP ViT-B/32 zero-shot",
            "siglip_vit_b16": "SigLIP ViT-B/16 zero-shot",
            "find_yolov8n_DIAGNOSTIC_rawconf": "DIAGNOSTIC: YOLOv8n conf>=0.001 (not FIND)"}


def build_report(scored: Dict[str, Any], ctx: Dict[str, Any], manual: str) -> str:
    L: List[str] = []
    ds = scored["dataset"]
    L += ["# TRACE-AI FIND benchmark find_v2 (real images) - REPORT", "",
          f"Status: **{BENCHMARK_STATUS}**. Not real-world validated. Not case evidence; nothing registered in any "
          f"database. Scored {scored['scored_at']} (scorer {SCORER_VERSION}); dataset fingerprint "
          f"`{scored['manifest_fingerprint'][:16]}`.", "", "> " + CONTAMINATION, "",
          "Reading the tables: `value [95% CI]`, bootstrap over the unit named in each table "
          f"({scored['settings']['bootstrap']}); `(n<10)` marks cells with too little data to interpret. "
          "Numbers are reported exactly as measured.", ""]
    L += ["## Dataset", "",
          f"- coco128: {ds['coco128_images']} labelled real photos ({len(ds['coco128_excluded'])} unlabelled images "
          f"excluded), {ds['objects']} ground-truth boxes, x {len(ds['conditions'])} conditions "
          f"({', '.join(ds['conditions'])}).",
          f"- Queries: {ds['queries']['class']} class queries (classes with >= 5 positive images), "
          f"{ds['queries']['phrasing']} natural phrasings / synonyms / misspellings, "
          f"{ds['queries']['negative_control']} negative controls (no COCO class: gun, pistol, car keys, wallet, "
          "laptop bag).",
          f"- Market-1501 test split: {ds['market1501']['queries']} queries, {ds['market1501']['gallery']} gallery "
          f"({ds['market1501']['gallery_junk_minus1']} junk, {ds['market1501']['gallery_distractors_0000']} "
          "distractors kept as negatives).", ""]
    t1 = scored["T1"]
    L += ["## T1 - text/class query to image retrieval (class queries)", "",
          "Unit: class queries. Gallery = all 126 images of that condition. FIND returns only images where the "
          "mapped class was detected at conf >= 0.25; CLIP ranks every image.", ""]
    st = scored.get("T1_backend_status", {})
    for name, s in st.items():
        if s.get("status") != "EXECUTED":
            L.append(f"- **{T1_NAMES.get(name, name)}: {s.get('status')}** - {s.get('reason')}")
    L.append("")
    hdr = "| Backend | Condition | n | mAP | P@1 | P@5 | P@10 | R@5 | R@10 | MRR | FP@10 |"
    L += [hdr, "|" + "---|" * 11]
    for name, per_cond in t1.items():
        for cond in C.CONDITIONS:
            if cond not in per_cond:
                continue
            cq = per_cond[cond]["class_queries"]
            L.append(f"| {T1_NAMES.get(name, name)} | {cond} | {cq['AP']['n']} | {f(cq['AP'])} | {f(cq['P@1'])} | "
                     f"{f(cq['P@5'])} | {f(cq['P@10'])} | {f(cq['R@5'])} | {f(cq['R@10'])} | {f(cq['RR'])} | "
                     f"{f(cq['FP@10'], 2)} |")
    L.append("")
    if scored.get("T1_paired_deltas"):
        L += ["### Paired differences (same queries), class queries", "",
              "| Comparison | Condition | n | delta AP | delta P@1 | delta R@10 |", "|---|---|---|---|---|---|"]
        for comp, per_cond in scored["T1_paired_deltas"].items():
            for cond, d in per_cond.items():
                dc = d["class"]
                L.append(f"| {comp} | {cond} | {dc['AP']['n']} | {f(dc['AP'])} | {f(dc['P@1'])} | {f(dc['R@10'])} |")
        L.append("")
    # Phrasings
    if "find_yolov8n" in t1:
        parse = scored["backend_meta"].get("find_query_parse", {})
        L += ["## T1 - natural phrasings, synonyms and misspellings (original images)", "",
              "FIND parses the query with its own `classify_query_mapping` (no proxy); CLIP receives "
              "`a photo of a {query}`. Unit for the summary row: phrasing queries.", "",
              "| Query | Intended | FIND mapping | FIND AP | CLIP AP |", "|---|---|---|---|---|"]
        orig = t1["find_yolov8n"]["original"]["per_query"]
        clip = t1.get("clip_vit_b32", {}).get("original", {}).get("per_query", {})
        for q in ctx["queries"]:
            if q["kind"] != "phrasing":
                continue
            p = parse.get(q["query_id"], {})
            mapping = f"{p.get('kind')} {p.get('classes')}" + (" OK" if p.get("mapping_matches_intended") else " WRONG")
            if p.get("suggestion"):
                mapping += f" (suggests '{p['suggestion']}', not searched)"
            L.append(f"| {q['text']} | {q['intended_classes'][0]} | {mapping} | {v(orig[q['query_id']]['AP'])} | "
                     f"{v(clip.get(q['query_id'], {}).get('AP'))} |")
        pq = t1["find_yolov8n"]["original"]["phrasing_queries"]
        L.append(f"| **mean (n={pq['AP']['n']})** | | {sum(1 for x in parse.values() if x['mapping_matches_intended'] and x['text'] in {q['text'] for q in ctx['queries'] if q['kind']=='phrasing'})}"
                 f"/{pq['AP']['n']} mapped to the intended class | {f(pq['AP'])} | "
                 f"{f(t1.get('clip_vit_b32', {}).get('original', {}).get('phrasing_queries', {}).get('AP'))} |")
        L.append("")
        L += ["### Negative controls (no COCO class exists)", "", "| Query | FIND mapping | FIND results | CLIP top-5 images contain |",
              "|---|---|---|---|"]
        nc_f = t1["find_yolov8n"]["original"]["negative_controls"]
        nc_c = t1.get("clip_vit_b32", {}).get("original", {}).get("negative_controls", {})
        for q in ctx["queries"]:
            if q["kind"] != "negative_control":
                continue
            p = parse.get(q["query_id"], {})
            top = nc_c.get(q["text"], {}).get("top5_image_classes")
            L.append(f"| {q['text']} | {p.get('kind')} | {nc_f[q['text']]['n_returned']} | "
                     f"{'; '.join(','.join(x[:3]) for x in top) if top else 'n/a'} |")
        L += ["", "CLIP always returns a ranking: it has no refusal mechanism for objects that are not in the "
              "gallery or not nameable, so a CLIP-based search would need an explicit score threshold and an "
              "unsupported-object policy before it could be trusted for queries such as 'gun'.", ""]
    # Per class
    big = sorted(q["text"] for q in ctx["queries"] if q["kind"] == "class"
                 and len(positives(ctx["gt"], q["intended_classes"])) >= M.INSUFFICIENT_N)
    L += ["## T1 - per class (original images)", "",
          "Unit: one query per class; AP CI from resampling gallery images. Only "
          f"{', '.join(big)} have >= 10 positive images in the gallery; every other per-class cell is marked "
          "insufficient.", "",
          "| Class | positives | FIND AP [CI] | FIND R@10 | CLIP AP [CI] | CLIP R@10 | DIAG AP |", "|---|---|---|---|---|---|---|"]
    if "find_yolov8n" in t1:
        pc = t1["find_yolov8n"]["original"]["per_class"]
        cc = t1.get("clip_vit_b32", {}).get("original", {}).get("per_class", {})
        dg = t1.get("find_yolov8n_DIAGNOSTIC_rawconf", {}).get("original", {}).get("per_class", {})
        for cls, r in sorted(pc.items(), key=lambda kv: -kv[1]["n_positive"]):
            def ap(x):
                if not x:
                    return "n/a"
                ci = x.get("AP_ci95_gallery_bootstrap")
                return f"{x['AP']:.3f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
            flag = " (n<10)" if r["insufficient"] else ""
            L.append(f"| {cls} | {r['n_positive']}{flag} | {ap(r)} | {v(r['R@10'])} | {ap(cc.get(cls))} | "
                     f"{v(cc.get(cls, {}).get('R@10'))} | {v(dg.get(cls, {}).get('AP'))} |")
        L.append("")
    # Buckets
    for key, title, note in (
            ("size", "object size (distance proxy)", "size of the largest target instance in the image (box area)"),
            ("occlusion", "occlusion PROXY", "box-overlap proxy of the least-covered target instance - NOT annotated "
                                             "occlusion"),
            ("clutter", "clutter (objects per image)", "ground-truth objects in the image")):
        L += [f"## T1 - by {title}", "", f"Bucket of each positive image = {note}. `hit@10` unit: (query, positive "
              "image) pairs, rank computed with the other positives removed; `AP` unit: class queries with a positive "
              "in the bucket (other positives ignored).", "",
              "| Backend | Condition | Bucket | hit@10 [CI] n | AP [CI] n |", "|---|---|---|---|---|"]
        for name in [n for n in ("find_yolov8n", "clip_vit_b32", "siglip_vit_b16") if n in t1]:
            for cond in C.CONDITIONS:
                for b, cel in t1[name][cond][f"by_{key}"].items():
                    L.append(f"| {T1_NAMES.get(name, name)} | {cond} | {b} | {f(cel['pair_hit@10'], show_n=True)} | "
                             f"{f(cel['AP_mean_over_queries'], show_n=True)} |")
        L.append("")
    L += ["## T1 - similar-looking distractor groups", "",
          "Unit: class queries of the group present in coco128 with >= 5 images. within-group AP ranks the target "
          "only against images containing a sibling class; sibling FP@10 = such images in the top 10.", "",
          "| Backend | Condition | Group (queries) | AP | within-group AP | sibling FP@10 | FP@10 |", "|---|---|---|---|---|---|---|"]
    for name in [n for n in ("find_yolov8n", "clip_vit_b32") if n in t1]:
        for cond in C.CONDITIONS:
            for g, r in t1[name][cond]["by_distractor_group"].items():
                L.append(f"| {T1_NAMES.get(name, name)} | {cond} | {g} ({', '.join(r['queries'])}) | {f(r['AP'], show_n=True)} | "
                         f"{f(r['within_group_AP'])} | {f(r['sibling_FP@10'], 2)} | {f(r['FP@10'], 2)} |")
    L.append("")
    # T2
    t2 = scored.get("T2_find_yolov8n") or {}
    if t2:
        L += ["## T2 - detection precision / recall at IoU 0.5 (FIND detector, conf >= 0.25)", "",
              "CLIP and SigLIP do not localise objects, so they have no T2 result. Overall CI: image-level cluster "
              "bootstrap.", "", "| Condition | TP | FP | FN | Precision [CI] | Recall [CI] |", "|---|---|---|---|---|---|"]
        for cond in C.CONDITIONS:
            o = t2[cond]["overall"]
            pci, rci = o["precision_ci95"] or [None, None], o["recall_ci95"] or [None, None]
            L.append(f"| {cond} | {o['tp']} | {o['fp']} | {o['fn']} | {v(o['precision'])} [{v(pci[0], 2)}, {v(pci[1], 2)}] | "
                     f"{v(o['recall'])} [{v(rci[0], 2)}, {v(rci[1], 2)}] |")
        L += ["", "Recall by size / occlusion proxy / clutter (unit: ground-truth objects):", "",
              "| Condition | " + " | ".join(f"size {b}" for b in C.SIZE_BUCKETS) + " | "
              + " | ".join(f"occ {b}" for b in C.OCCLUSION_BUCKETS) + " |", "|---|" + "---|" * 6]
        for cond in C.CONDITIONS:
            rs, ro = t2[cond]["recall_by_size"], t2[cond]["recall_by_occlusion"]
            L.append(f"| {cond} | " + " | ".join(f(rs.get(b), show_n=True) for b in C.SIZE_BUCKETS) + " | "
                     + " | ".join(f(ro.get(b), show_n=True) for b in C.OCCLUSION_BUCKETS) + " |")
        L += ["", "Per class, original images (classes with >= 10 ground-truth objects; full table in results_scored.json):",
              "", "| Class | recall [CI] n | precision [CI] n |", "|---|---|---|"]
        rc, pc2 = t2["original"]["recall_by_class"], t2["original"]["precision_by_class"]
        for cls in sorted(rc, key=lambda k: -rc[k]["n"]):
            if rc[cls]["n"] >= 10:
                L.append(f"| {cls} | {f(rc[cls], show_n=True)} | {f(pc2.get(cls), show_n=True)} |")
        L.append("")
    # T3
    t3 = scored.get("T3") or {}
    if t3:
        names = {"find_histogram": "FIND reference-photo HSV histogram", "osnet": "OSNet-x1.0 (MSMT17 weights)",
                 "clip_vit_b32": "CLIP ViT-B/32 image embedding", "siglip_vit_b16": "SigLIP ViT-B/16 image embedding"}
        L += ["## T3 - reference-image retrieval, Market-1501 (standard query/gallery protocol)", "",
              "Unit: queries with at least one cross-camera positive.", "",
              "| Backend | n | Rank-1 | Rank-5 | Rank-10 | mAP | MRR |", "|---|---|---|---|---|---|---|"]
        for name, r in t3.items():
            L.append(f"| {names.get(name, name)} | {r['valid_queries']} | {f(r['Rank-1'])} | {f(r['Rank-5'])} | "
                     f"{f(r['Rank-10'])} | {f(r['mAP'])} | {f(r['MRR'])} |")
        if scored.get("T3_paired_deltas"):
            L += ["", "| Paired comparison | delta mAP [CI] | delta Rank-1 [CI] |", "|---|---|---|"]
            for comp, d in scored["T3_paired_deltas"].items():
                L.append(f"| {comp} | {f(d['AP'])} | {f(d['rank1'])} |")
        L.append("")
    # Latency / VRAM
    meta = scored["backend_meta"]
    L += ["## Latency and VRAM (RTX 3050 Laptop 4 GB; one GPU job at a time)", "",
          "| Backend | Task | Device | Index ms/image | Query ms | Peak VRAM allocated MB |", "|---|---|---|---|---|---|"]
    fm = meta.get("find_yolov8n")
    if fm:
        lat = fm["latency"]
        L.append(f"| FIND YOLOv8n | T1/T2 | {fm['device']['device']} | {lat['find_detect_ms_per_image_mean']} (detect, "
                 f"no index kept) | parse {lat['query_parse_ms_mean']} + N x detect per search; "
                 f"{lat['rank_from_cached_detections_ms_mean']} over cached detections | {fm['vram']['peak_allocated_mb']} |")
    for name in ("clip_vit_b32", "siglip_vit_b16"):
        m = meta.get(name)
        if not m:
            continue
        if m.get("T1_latency"):
            L.append(f"| {name} | T1 | {m['device']} | {m['T1_latency']['index_ms_per_image_mean']} | "
                     f"{m['T1_latency']['query_ms_mean']} | {m['vram'].get('peak_allocated_mb')} |")
        if m.get("T3_latency"):
            L.append(f"| {name} | T3 | {m['device']} | {m['T3_latency']['index_ms_per_image']} | "
                     f"{m['T3_latency']['query_ms_mean']} | {m['vram'].get('peak_allocated_mb')} |")
    for name in ("find_histogram", "osnet"):
        m = meta.get(f"T3_{name}")
        if m:
            dev = m["device"] if isinstance(m["device"], str) else f"{m['device'].get('coordinator')} ({m['device'].get('dtype')})"
            L.append(f"| {name} | T3 | {dev} | {m['latency']['index_ms_per_image']} | {m['latency']['query_ms_mean']} | "
                     f"{m['vram'].get('peak_allocated_mb')} |")
    L += ["", "Peak VRAM for CLIP/SigLIP is per model over its T1 + T3 runs (fp32). Index ms/image includes image "
          "decode and preprocessing; see results files for forward-only times. FIND's detect time is one "
          "`model.track(persist=False)` call per still image (tracker rebuilt per call); a plain `predict` on the "
          "same images took "
          f"{fm['latency']['diagnostic_predict_ms_per_image_mean'] if fm else 'n/a'} ms/image. Other processes "
          "(a Streamlit app, another test run) shared the GPU during these runs, so latencies are indicative; "
          "peak VRAM is per process (torch allocator) and not affected.", ""]
    L += ["<!-- MANUAL:BEGIN -->", manual.strip() if manual else "## Findings\n\n(to be written)", "<!-- MANUAL:END -->", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score every find_v2 backend result and write REPORT.md.")
    ap.parse_args(argv)
    scored, ctx = score_all()
    C.write_json_atomic(C.DATA_DIR / "results_scored.json", _strip_private(scored))
    rp = C.DATA_DIR / "REPORT.md"
    manual = ""
    if rp.is_file():
        m = re.search(r"<!-- MANUAL:BEGIN -->(.*?)<!-- MANUAL:END -->", rp.read_text(encoding="utf-8"), re.S)
        manual = m.group(1) if m else ""
    C.check_output_dir(rp.parent)
    rp.write_text(build_report(scored, ctx, manual), encoding="utf-8")
    print(f"{BENCHMARK_STATUS}: wrote results_scored.json and REPORT.md")
    for name, per_cond in scored["T1"].items():
        print(name, {c: per_cond[c]["class_queries"]["AP"]["value"] for c in per_cond})
    for name, r in scored["T3"].items():
        print(name, r["Rank-1"]["value"], r["mAP"]["value"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
