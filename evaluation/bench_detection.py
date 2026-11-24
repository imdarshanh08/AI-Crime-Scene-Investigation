"""Object-detection benchmark: YOLOv8n on human-labelled images.

Default dataset: COCO128 (first 128 COCO train2017 images with human box labels,
downloaded by Ultralytics). This measures the detector on general images, not on
CCTV footage; the CCTV-specific measurement comes from the labelled case scenario
(see evaluation/scenario.py).

Usage:  python -m evaluation.bench_detection [--data coco128.yaml] [--imgsz 640]
"""

from __future__ import annotations

import argparse
import time

from core.config import ROOT, get_logger
from evaluation.results import save_result

log = get_logger("bench.detection")

# Classes that matter for this application (COCO names).
FOCUS_CLASSES = ["person", "car", "motorcycle", "bicycle", "truck", "bus", "backpack", "handbag", "suitcase",
                 "cell phone", "knife"]


def run(data: str = "coco128.yaml", imgsz: int = 640, conf: float = 0.001, iou: float = 0.6) -> dict:
    import torch
    from ultralytics import YOLO

    from services.detection.yolo_detector import _weights_path

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(_weights_path())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res = model.val(data=data, imgsz=imgsz, conf=conf, iou=iou, device=device, batch=8, plots=False,
                    verbose=False, project=str(ROOT / "runs" / "eval"), name="detection", exist_ok=True)
    elapsed = time.perf_counter() - t0
    box = res.box
    names = res.names
    per_class = {}
    for i, cls_idx in enumerate(box.ap_class_index):
        name = names[int(cls_idx)]
        p, r, ap50, ap = box.class_result(i)
        per_class[name] = {"precision": float(p), "recall": float(r), "AP50": float(ap50), "AP50_95": float(ap)}
    mp, mr = float(box.mp), float(box.mr)
    metrics = {
        "precision": mp, "recall": mr, "f1": (2 * mp * mr / (mp + mr)) if mp + mr else 0.0,
        "mAP50": float(box.map50), "mAP50_95": float(box.map),
        "focus_classes": {c: per_class[c] for c in FOCUS_CLASSES if c in per_class},
        "speed_ms_per_image": {k: round(v, 2) for k, v in res.speed.items()},
        "wall_time_s": round(elapsed, 1),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1) if torch.cuda.is_available() else None,
    }
    path = save_result(
        "detection", metrics,
        dataset={"name": data.replace(".yaml", ""), "images": int(getattr(res, "seen", 0) or 0) or 128,
                 "labels": "human-annotated COCO boxes", "domain": "general images (not CCTV)"},
        method=f"YOLOv8n, imgsz={imgsz}, conf={conf}, NMS IoU={iou}, device={device}",
        notes="Precision/recall are Ultralytics' mean over classes at the F1-optimal confidence; "
              "mAP50 and mAP50-95 follow the COCO protocol.",
        details={"per_class": per_class},
    )
    log.info("detection benchmark saved to %s", path)
    return {"path": str(path), **metrics}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="coco128.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    out = run(a.data, a.imgsz)
    print({k: v for k, v in out.items() if k not in ("focus_classes",)})
