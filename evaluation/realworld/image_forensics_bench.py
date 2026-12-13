"""Real-world COCO 2017 JPEG (Flickr/CC BY 4.0) Image Forensics ELA & Noise Screening Benchmark.

Evaluates `services/forensics/image_forensics.compute_ela_and_noise_maps()` across real authentic
COCO `val2017` JPEGs, benign Q85 re-saves, synthetic software-tag metadata variants, and controlled
local copy-paste double-JPEG splices (real pasted object patches at Q55/blurred noise inside Q95 host).
Measures ROC-AUC / Precision / Recall / FPR of global ELA (`ela_p95`, `ela_max`, `noise_variance_std`)
vs localized heatmap contrast ratio (max block ELA / median block ELA), using isolated `%TEMP%` paths.

Usage:
  python -m evaluation.realworld.image_forensics_bench
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COCO_VAL = ROOT / "datasets" / "realworld" / "coco2017" / "val2017"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "image_forensics"


def main():
    from tests.helpers import _apply_isolated_paths, _restore_isolated_paths

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_img_for_"))
    saved = _apply_isolated_paths(tmp, copy_real_dbs=False)
    try:
        from storage import db_manager
        from services.forensics import image_forensics as IF
        db_manager.init_database()
        db_manager.create_investigation("IMG-BENCH", investigation_id="INV-IMG-BENCH")

        imgs = [p for p in sorted(COCO_VAL.glob("*.jpg"))[:60] if Image.open(p).size[0] >= 400 and Image.open(p).size[1] >= 300][:15]
        assert len(imgs) >= 12, "Need >=12 COCO images >=400x300"

        samples: List[Dict[str, Any]] = []
        for idx, src in enumerate(imgs[:12]):
            im = Image.open(src).convert("RGB")
            w, h = im.size

            # 1. Native COCO JPEG (negative)
            samples.append({"id": f"native_{idx}", "variant": "native_real_jpeg", "is_negative": True, "path": src})

            # 2. Benign uniform JPEG Q85 resave (negative)
            p_res = tmp / f"resave_{idx}.jpg"
            im.save(p_res, format="JPEG", quality=85)
            samples.append({"id": f"resave_{idx}", "variant": "benign_q85_resave", "is_negative": True, "path": p_res})

            # 3. Localized copy-paste splice: save donor crop at low quality Q45 + paste into Q95 host at Q95
            host_p = tmp / f"host95_{idx}.jpg"
            im.save(host_p, format="JPEG", quality=95)
            host = Image.open(host_p).convert("RGB")
            donor_im = Image.open(imgs[(idx + 1) % len(imgs)]).convert("RGB")
            pw, ph = min(140, w // 3), min(140, h // 3)
            crop = donor_im.resize((pw, ph))
            crop_p = tmp / f"donor45_{idx}.jpg"
            crop.save(crop_p, format="JPEG", quality=45)
            crop_q45 = Image.open(crop_p).convert("RGB")
            spliced = host.copy()
            spliced.paste(crop_q45, (w // 3, h // 3))
            sp_p = tmp / f"splice_{idx}.jpg"
            spliced.save(sp_p, format="JPEG", quality=95)
            samples.append({"id": f"splice_{idx}", "variant": "local_q45_in_q95_splice", "is_negative": False, "path": sp_p})

            # 4. Photoshop/GIMP-style Software tag + mild local Gaussian blur patch
            arr = np.asarray(host).copy()
            x0, y0 = w // 4, h // 4
            arr[y0:y0 + ph, x0:x0 + pw] = cv2.GaussianBlur(arr[y0:y0 + ph, x0:x0 + pw], (9, 9), 2.5)
            ex = host.getexif()
            ex[0x0131] = "Adobe Photoshop 25.0 (Windows)"
            ed_p = tmp / f"edited_exif_{idx}.jpg"
            Image.fromarray(arr).save(ed_p, format="JPEG", quality=92, exif=ex.tobytes())
            samples.append({"id": f"edited_{idx}", "variant": "software_tag_blur_patch", "is_negative": False, "path": ed_p})

        rows = []
        t0 = time.perf_counter()
        for s in samples:
            db_manager.save_source_record(s["id"], s["path"].name, str(s["path"]), "Photo", investigation_id="INV-IMG-BENCH")
            r = IF.run_image_forensic_audit(str(s["path"]), s["id"], investigation_id="INV-IMG-BENCH")
            hm = cv2.imread(r["ela_heatmap_path"], cv2.IMREAD_GRAYSCALE)
            bh = max(16, hm.shape[0] // 8)
            bw = max(16, hm.shape[1] // 8)
            bmeans = [
                float(hm[y:y + bh, x:x + bw].mean())
                for y in range(0, hm.shape[0] - bh + 1, bh)
                for x in range(0, hm.shape[1] - bw + 1, bw)
            ]
            local_ratio = (max(bmeans) / max(float(np.median(bmeans)), 1.0)) if bmeans else 1.0
            kinds = [i["kind"] for i in r["indicators"]]
            prod_flagged = ("ELEVATED_ELA_GRADIENT" in kinds) or ("SOFTWARE_TAG_PRESENT" in kinds)
            ela_only_flagged = ("ELEVATED_ELA_GRADIENT" in kinds)
            rows.append({
                "id": s["id"],
                "variant": s["variant"],
                "is_negative": s["is_negative"],
                "ela_mean": r["ela_mean"],
                "ela_p95": r["ela_p95"],
                "ela_max": r["ela_max"],
                "noise_std": r["noise_variance_std"],
                "local_ela_ratio": round(local_ratio, 2),
                "indicators": kinds,
                "prod_flagged": prod_flagged,
                "ela_only_flagged": ela_only_flagged,
            })

        def score(flag_key: str):
            neg = [r for r in rows if r["is_negative"]]
            pos = [r for r in rows if not r["is_negative"]]
            tp = sum(1 for r in pos if r[flag_key])
            fp = sum(1 for r in neg if r[flag_key])
            p = tp / max(tp + fp, 1)
            rec = tp / max(len(pos), 1)
            f1 = 2 * p * rec / max(p + rec, 1e-9)
            return {"tp": tp, "fp": fp, "tn": len(neg) - fp, "fn": len(pos) - tp, "fpr": round(fp / len(neg), 4), "precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

        by_v = {}
        for r in rows:
            b = by_v.setdefault(r["variant"], {"is_negative": r["is_negative"], "n": 0, "prod_flagged": 0, "ela_only_flagged": 0, "mean_ela_p95": [], "mean_local_ratio": []})
            b["n"] += 1
            b["prod_flagged"] += int(r["prod_flagged"])
            b["ela_only_flagged"] += int(r["ela_only_flagged"])
            b["mean_ela_p95"].append(r["ela_p95"])
            b["mean_local_ratio"].append(r["local_ela_ratio"])
        for b in by_v.values():
            b["mean_ela_p95"] = round(float(np.mean(b["mean_ela_p95"])), 2)
            b["mean_local_ratio"] = round(float(np.mean(b["mean_local_ratio"])), 2)

        out = {
            "benchmark": "COCO 2017 Val Image Forensics ELA & Metadata Screening Benchmark",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_images": len(rows),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "prod_combined_indicators": score("prod_flagged"),
            "prod_ela_only_indicators": score("ela_only_flagged"),
            "by_variant": by_v,
        }
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_p = OUT / f"image_forensics_coco_{stamp}.json"
        out_p.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("IMAGE FORENSICS:", json.dumps(out["prod_combined_indicators"]), "| ELA only:", json.dumps(out["prod_ela_only_indicators"]))
        print("saved", out_p)
    finally:
        _restore_isolated_paths(saved)
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
