"""Build the find_v2 dataset: manifest (sha256 per file), ground truth with scenario labels, degraded copies, queries.

Sources (local only, nothing downloaded):
* ``datasets/coco128`` - 128 real COCO train2017 photos with YOLO-format boxes for the 80 COCO classes.
* ``datasets/Market-1501-v15.09.15`` - person re-ID crops (query + bounding_box_test).

Derived here, never overwriting a source file:
* four deterministic degraded COPIES of every coco128 image (low_light, jpeg_q20, blur, down_up), labelled
  "synthetic degradation of real images", written under ``outputs/benchmarks/find_v2/images/<condition>/``;
* ``ground_truth.json``: per image, pixel boxes with COCO size bucket (box area), an occlusion PROXY
  (fraction of the box covered by other ground-truth boxes - not annotated occlusion), clutter bucket;
* ``queries.json``: class queries (classes with >= 5 positive images), natural FIND phrasings/synonyms/
  misspellings with the benchmark's INTENDED class, and negative controls (no COCO class);
* ``manifest.json``: every file with sha256, source dataset, licence/terms and original path.

Usage (project venv or any Python with numpy + opencv):
  .venv/Scripts/python.exe -m evaluation.find_benchmark.v2.build_dataset [--verify]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS, DATASET_VERSION
from evaluation.find_benchmark.v2 import common as C

BUILDER_VERSION = "2.0.0"

COCO_TERMS = ("Images: COCO 2017 train images, originally from Flickr; use is subject to the COCO Terms of Use and "
              "each image's Flickr licence. Annotations: COCO Consortium, CC BY 4.0. Packaging: Ultralytics coco128 "
              "(first 128 train2017 images, YOLO-format labels); the LICENSE file shipped in datasets/coco128 is the "
              "GPL-3.0 text of the COCO2YOLO conversion tooling.")
MARKET_TERMS = ("Market-1501 v15.09.15 (Zheng et al., ICCV 2015): research / non-commercial use only. Local copy; "
                "no redistribution. Person crops are used for appearance-retrieval benchmarking only - no "
                "identification of any person (D8).")
DEGRADED_TERMS = ("Derivative of a coco128 image (same terms as the source image): synthetic degradation of real "
                  "images, generated deterministically by this script. Not evidence.")

# Natural FIND phrasings: (query text, INTENDED COCO class decided by the benchmark, note). The intended class
# is fixed here, independently of FIND, so FIND's own parsing can be scored against it.
PHRASINGS = [
    ("find my handbag", "handbag", "natural phrasing"),
    ("my black handbag", "handbag", "attribute + class"),
    ("purse", "handbag", "same-object synonym (FIND variant table)"),
    ("hand bag", "handbag", "spacing variant"),
    ("handbg", "handbag", "misspelling not in FIND's variant table"),
    ("mobile phone", "cell phone", "synonym"),
    ("cellphone", "cell phone", "spacing variant"),
    ("smartphone", "cell phone", "synonym"),
    ("phone", "cell phone", "short synonym"),
    ("mug", "cup", "same-object synonym"),
    ("coffee cup", "cup", "modifier + class"),
    ("cups", "cup", "plural"),
    ("bottel", "bottle", "misspelling in FIND's variant table"),
    ("botle", "bottle", "misspelling in FIND's variant table"),
    ("water bottle", "bottle", "compound synonym"),
    ("tv remote", "remote", "compound synonym"),
    ("remote control", "remote", "synonym"),
    ("sofa", "couch", "synonym"),
    ("motorbike", "motorcycle", "synonym"),
    ("aeroplane", "airplane", "British spelling"),
    ("teddy", "teddy bear", "short form"),
    ("fridge", "refrigerator", "synonym"),
    ("cars", "car", "plural"),
    ("a red car", "car", "attribute + class"),
    ("where is the dog", "dog", "natural phrasing"),
    ("puppy", "dog", "synonym not in FIND's tables"),
    ("persn", "person", "misspelling not in FIND's variant table"),
    ("people", "person", "plural not handled by FIND's singulariser"),
    ("man", "person", "synonym not in FIND's tables"),
    ("table", "dining table", "short form not in FIND's tables"),
    ("plant", "potted plant", "short form not in FIND's tables"),
    ("knives", "knife", "irregular plural"),
    ("clocks", "clock", "plural"),
    ("lorry", "truck", "British synonym not in FIND's tables"),
]

# Negative controls: no COCO class exists for these; a correct system refuses rather than substituting.
NEGATIVE_CONTROLS = [
    ("gun", "firearm: no COCO class (YOLOv8n has no firearm class)"),
    ("pistol", "firearm: no COCO class"),
    ("car keys", "keys: no COCO class; 'car' is a modifier"),
    ("wallet", "no COCO class (proxy-only in FIND)"),
    ("laptop bag", "no COCO class; 'laptop' is a modifier"),
]


# ------------------------------------------------------------------------------------------------
# Labels
# ------------------------------------------------------------------------------------------------

def parse_yolo_labels(text: str, width: int, height: int) -> List[Dict[str, Any]]:
    objs = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:5])
        x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
        x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
        objs.append({"class_id": cid, "class": C.COCO80[cid], "bbox": [round(x1, 2), round(y1, 2), round(x2, 2),
                                                                      round(y2, 2)]})
    return objs


def occlusion_proxy(boxes: List[List[float]]) -> List[float]:
    """Fraction of each box's pixels covered by the union of the OTHER boxes (a proxy, not annotated occlusion)."""
    out = []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        w, h = max(0, x2 - x1), max(0, y2 - y1)
        if w == 0 or h == 0:
            out.append(0.0)
            continue
        mask = np.zeros((h, w), dtype=bool)
        for j, o in enumerate(boxes):
            if j == i:
                continue
            ox1, oy1, ox2, oy2 = (int(round(v)) for v in o)
            ix1, iy1 = max(x1, ox1) - x1, max(y1, oy1) - y1
            ix2, iy2 = min(x2, ox2) - x1, min(y2, oy2) - y1
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = True
        out.append(round(float(mask.mean()), 4))
    return out


def annotate_image(image_id: str, objs: List[Dict[str, Any]], width: int, height: int) -> Dict[str, Any]:
    occ = occlusion_proxy([o["bbox"] for o in objs])
    for o, f in zip(objs, occ):
        x1, y1, x2, y2 = o["bbox"]
        area = (x2 - x1) * (y2 - y1)
        o["area_px"] = round(area, 1)
        o["size_bucket"] = C.size_bucket(area)
        o["occlusion_proxy"] = f
        o["occlusion_bucket"] = C.occlusion_bucket(f)
    return {"image_id": image_id, "width": width, "height": height, "n_objects": len(objs),
            "clutter_bucket": C.clutter_bucket(len(objs)), "classes": sorted({o["class"] for o in objs}),
            "camera_angle": "unavailable (not annotated in coco128)", "objects": objs}


# ------------------------------------------------------------------------------------------------
# Degradations (deterministic)
# ------------------------------------------------------------------------------------------------

def _seed_for(image_id: str, condition: str, seed: int = C.SEED) -> int:
    return int(hashlib.sha256(f"{seed}:{image_id}:{condition}".encode()).hexdigest()[:8], 16)


def degrade(img: np.ndarray, condition: str, image_id: str, seed: int = C.SEED):
    """Return (bytes, extension) of the degraded copy; the input array is never modified."""
    import cv2

    if condition == "low_light":
        x = img.astype(np.float32) / 255.0
        x = np.power(x, 2.5) * 0.6 * 255.0
        rng = np.random.default_rng(_seed_for(image_id, condition, seed))
        x = x + rng.normal(0.0, 6.0, size=x.shape)
        out = np.clip(np.round(x), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", out)
        return buf.tobytes(), ".png"
    if condition == "jpeg_q20":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
        return buf.tobytes(), ".jpg"
    if condition == "blur":
        out = cv2.GaussianBlur(img, (0, 0), sigmaX=3.0, sigmaY=3.0)
        ok, buf = cv2.imencode(".png", out)
        return buf.tobytes(), ".png"
    if condition == "down_up":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".png", out)
        return buf.tobytes(), ".png"
    raise ValueError(f"unknown condition {condition}")


# ------------------------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------------------------

def build(out_dir: Path = C.DATA_DIR, include_market: bool = True) -> Dict[str, Any]:
    import cv2

    out = C.check_output_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(C.COCO128_IMAGES.glob("*.jpg"))
    if not images:
        raise SystemExit(f"coco128 images not found in {C.COCO128_IMAGES}")

    gt_images: Dict[str, Any] = {}
    coco_files: List[Dict[str, Any]] = []
    label_files: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    image_stems = {p.stem for p in images}
    orphan_labels = [{"path": C.rel(lp), "sha256": C.sha256_file(lp), "reason": "label file without an image"}
                     for lp in sorted(C.COCO128_LABELS.glob("*.txt")) if lp.stem not in image_stems]
    for p in images:
        iid = p.stem
        lp = C.COCO128_LABELS / f"{iid}.txt"
        if not lp.is_file():
            # No label file: it may be a true background or missing annotations; it cannot be a verified
            # negative, so it is left out of the gallery rather than guessed.
            excluded.append({"image_id": iid, "path": C.rel(p), "sha256": C.sha256_file(p),
                             "reason": "no label file in coco128 (cannot be used as a verified negative)"})
            continue
        img = cv2.imread(str(p))
        if img is None:
            raise SystemExit(f"unreadable image {p}")
        h, w = img.shape[:2]
        text = lp.read_text(encoding="utf-8")
        label_files.append({"image_id": iid, "path": C.rel(lp), "sha256": C.sha256_file(lp),
                            "source_dataset": "coco128", "licence": COCO_TERMS, "original_path": C.rel(lp)})
        gt_images[iid] = annotate_image(iid, parse_yolo_labels(text, w, h), w, h)
        orig_sha = C.sha256_file(p)
        coco_files.append({"image_id": iid, "condition": "original", "path": C.rel(p), "sha256": orig_sha,
                           "source_dataset": "coco128", "licence": COCO_TERMS, "original_path": C.rel(p),
                           "derivation": "none (read in place, never modified)", "width": w, "height": h})
        for cond in C.CONDITIONS[1:]:
            data, ext = degrade(img, cond, iid)
            dp = out / "images" / cond / f"{iid}{ext}"
            dp.parent.mkdir(parents=True, exist_ok=True)
            if dp.resolve() == p.resolve():
                raise RuntimeError("refusing to overwrite a source image")
            dp.write_bytes(data)
            coco_files.append({"image_id": iid, "condition": cond, "path": C.rel(dp),
                               "sha256": hashlib.sha256(data).hexdigest(), "source_dataset": "coco128 (derived)",
                               "licence": DEGRADED_TERMS, "original_path": C.rel(p), "original_sha256": orig_sha,
                               "derivation": C.CONDITION_NOTES[cond], "width": w, "height": h})

    # Queries: class queries for every class with enough positive images, phrasings, negative controls.
    pos_count: Dict[str, int] = {}
    for g in gt_images.values():
        for c in g["classes"]:
            pos_count[c] = pos_count.get(c, 0) + 1
    class_queries = sorted(c for c, n in pos_count.items() if n >= C.MIN_POSITIVES_FOR_QUERY)
    queries = [{"query_id": f"C-{c.replace(' ', '_')}", "text": c, "kind": "class", "intended_classes": [c],
                "positives_original": pos_count[c], "note": "class name"} for c in class_queries]
    skipped_phrasings = []
    for i, (text, cls, note) in enumerate(PHRASINGS):
        if cls not in class_queries:
            skipped_phrasings.append({"text": text, "intended": cls, "positives": pos_count.get(cls, 0),
                                      "reason": f"fewer than {C.MIN_POSITIVES_FOR_QUERY} positive images"})
            continue
        queries.append({"query_id": f"P-{i:02d}", "text": text, "kind": "phrasing", "intended_classes": [cls],
                        "positives_original": pos_count[cls], "note": note})
    for i, (text, note) in enumerate(NEGATIVE_CONTROLS):
        queries.append({"query_id": f"N-{i:02d}", "text": text, "kind": "negative_control", "intended_classes": [],
                        "positives_original": 0, "note": note})

    gt = {"dataset_version": DATASET_VERSION, "status": BENCHMARK_STATUS, "builder_version": BUILDER_VERSION,
          "label_definitions": {
              "bbox": "pixel xyxy from coco128 YOLO labels (normalised cx,cy,w,h x image size), clipped to the image",
              "size_bucket": "COCO area buckets on the BOX area (COCO itself uses mask area): small < 32^2, "
                             "medium < 96^2, large >= 96^2 px. Also the distance proxy.",
              "occlusion_proxy": "PROXY, not annotated occlusion: fraction of the box covered by the union of the other "
                                 "ground-truth boxes in the image. Overlap does not tell who is in front.",
              "occlusion_bucket": "none < 0.05, partial < 0.5, heavy >= 0.5 (of occlusion_proxy)",
              "clutter_bucket": "ground-truth objects in the image: 0, 1, 2-4, 5-9, 10+",
              "camera_angle": "unavailable: neither coco128 nor Market-1501 annotates camera angle",
              "distractor_groups": C.DISTRACTOR_GROUPS},
          "images": gt_images}
    gt_path = C.write_json_atomic(out / "ground_truth.json", gt)
    q_path = C.write_json_atomic(out / "queries.json", {
        "dataset_version": DATASET_VERSION, "min_positive_images_for_class_query": C.MIN_POSITIVES_FOR_QUERY,
        "note": "intended_classes are fixed by the benchmark, independently of FIND's parser.",
        "skipped_phrasings": skipped_phrasings, "queries": queries})

    market: Dict[str, Any] = {"included": False}
    if include_market:
        market = build_market_manifest()

    source_meta = []
    for f in ("LICENSE", "README.txt"):
        p = C.COCO128_DIR / f
        if p.is_file():
            source_meta.append({"path": C.rel(p), "sha256": C.sha256_file(p)})
    all_entries = coco_files + label_files + market.get("files", [])
    fp = hashlib.sha256("\n".join(f"{e['path']} {e['sha256']}" for e in
                                  sorted(all_entries, key=lambda e: e["path"])).encode()).hexdigest()
    manifest = {
        "dataset_version": DATASET_VERSION, "status": BENCHMARK_STATUS, "builder_version": BUILDER_VERSION,
        "built_at": C.now_iso(), "seed": C.SEED, "content_fingerprint_sha256": fp,
        "not_case_evidence": "Benchmark data only. Never register any of these files in a TRACE-AI case or database.",
        "conditions": C.CONDITION_NOTES,
        "coco128": {"source_dir": C.rel(C.COCO128_DIR), "terms": COCO_TERMS, "source_metadata_files": source_meta,
                    "images_in_source": len(images), "images": len(gt_images), "excluded_images": excluded,
                    "orphan_label_files": orphan_labels, "files": coco_files, "label_files": label_files,
                    "contamination": "coco128 images are COCO train2017 images: YOLOv8n was trained on them."},
        "ground_truth": {"path": C.rel(gt_path), "sha256": C.sha256_file(gt_path)},
        "queries": {"path": C.rel(q_path), "sha256": C.sha256_file(q_path)},
        "market1501": market,
    }
    C.write_json_atomic(out / "manifest.json", manifest)
    return manifest


def build_market_manifest() -> Dict[str, Any]:
    files, skipped = [], []
    for split in ("query", "bounding_box_test"):
        for p in sorted((C.MARKET_DIR / split).iterdir()):
            parsed = C.market_parse(p.name)
            if parsed is None:
                skipped.append({"path": C.rel(p), "reason": "not a Market-1501 image name"})
                continue
            pid, cam = parsed
            files.append({"split": split, "path": C.rel(p), "sha256": C.sha256_file(p), "person_id": pid,
                          "camera": cam, "source_dataset": "Market-1501-v15.09.15", "original_path": C.rel(p)})
    q = [f for f in files if f["split"] == "query"]
    g = [f for f in files if f["split"] == "bounding_box_test"]
    return {"included": True, "source_dir": C.rel(C.MARKET_DIR), "terms": MARKET_TERMS,
            "queries": len(q), "gallery": len(g), "query_identities": len({f["person_id"] for f in q}),
            "gallery_junk_minus1": sum(1 for f in g if f["person_id"] == -1),
            "gallery_distractors_0000": sum(1 for f in g if f["person_id"] == 0),
            "protocol": "standard single-query: per query, gallery images of the same id from the same camera and "
                        "junk (-1) are excluded; distractors (0000) stay as negatives.",
            "skipped": skipped, "files": files}


def verify(data_dir: Path = C.DATA_DIR) -> List[str]:
    m = C.load_manifest(data_dir)
    entries = m["coco128"]["files"] + m["coco128"]["label_files"] + m["market1501"].get("files", [])
    entries += [m["ground_truth"], m["queries"]]
    return C.verify_files(entries)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build or verify the find_v2 dataset (real images, local only).")
    ap.add_argument("--verify", action="store_true", help="re-hash every file and compare with the manifest")
    ap.add_argument("--no-market", action="store_true")
    args = ap.parse_args(argv)
    if args.verify:
        problems = verify()
        print("OK: every manifest checksum matches" if not problems else "\n".join(problems[:50]))
        return 0 if not problems else 1
    m = build(include_market=not args.no_market)
    print(f"{BENCHMARK_STATUS}: {m['coco128']['images']} coco128 images x {len(C.CONDITIONS)} conditions; "
          f"Market-1501 {m['market1501'].get('queries')} queries / {m['market1501'].get('gallery')} gallery; "
          f"fingerprint {m['content_fingerprint_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
