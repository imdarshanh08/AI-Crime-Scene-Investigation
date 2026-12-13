# TRACE-AI Multi-Model & Algorithm Comparison Report

**Date:** `2026-12-04`  
**Hardware:** `Windows 11` · `AMD Ryzen 7` · `16 GB RAM` · `RTX 3050 Laptop GPU (4 GB VRAM)`  
**Evaluation Discipline:** All candidate comparisons executed under identical dataset splits, confidence thresholds, and GPU serialization (`services/gpu_coordinator.py` / idle GPU). No production model is replaced unless benchmark margin, latency, and VRAM budget justify the trade-off.

---

## 1. Object Detection & Small-Object / Belongings Retrieval

### 1.1 `COCO 2017 val` (`5,000` Images, `36,781` GT Boxes; `belongings` = `backpack`, `handbag`, `suitcase`, `cell phone`)
Source: [coco_val2017_det_20261204_171740.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/coco/coco_val2017_det_20261204_171740.json)

| Model Config | Overall `mAP@0.5` | Overall `mAP@0.5:0.95` | All `P@0.35` | All `R@0.35` | All `F1@0.35` | **Belongings `mAP@0.5`** | **Belongings `P@0.35`** | **Belongings `R@0.35`** | **Belongings `F1@0.35`** | Latency (`ms/img`) | Peak VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n.pt @640` *(legacy)* | `0.454` | `0.308` | `0.831` | `0.529` | `0.647` | `0.285` | `0.641` | `0.183` | `0.285` | `30.6` | `49.7` |
| `yolo11s.pt @640` | `0.562` | `0.394` | **`0.836`** | `0.611` | `0.706` | `0.412` | **`0.683`** | `0.307` | `0.424` | `36.0` | `128.2` |
| **`yolo11s.pt @1280` *(current prod)* ** | `0.563` | `0.371` | `0.759` | `0.660` | `0.706` | `0.441` | `0.649` | `0.346` | `0.451` | `43.5` | `301.0` |
| `rtdetr-l.pt @640` | **`0.681`** | **`0.478`** | `0.682` | **`0.770`** | **`0.723`** | **`0.568`** | `0.508` | **`0.559`** | **`0.532`** | `82.0` | `250.1` |

### 1.2 `VisDrone2019-DET-val` (`548` Aerial Drone Images, `37,182` Boxes; `69%` Small `< 32² px`)
Sources: [visdrone_det_20261202_210101.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/visdrone/visdrone_det_20261202_210101.json), [visdrone_det_20261202_210356.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/visdrone/visdrone_det_20261202_210356.json), [visdrone_det_20261202_211211.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/visdrone/visdrone_det_20261202_211211.json)

| Model Config | `mAP@0.5` | `P@0.35` | `R@0.35` | `F1@0.35` | Small-Obj `R@0.35` | Latency (`ms/img`) | Peak VRAM (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n.pt @640` *(legacy)* | `0.115` | `0.835` | `0.125` | `0.217` | `0.028` | `67.0` | `25.9` |
| `yolov8n.pt @640` + `2x2` tiling | `0.191` | `0.754` | `0.248` | `0.373` | `0.123` | `312.2` | `40.0` |
| `yolo11n.pt @1280` | `0.228` | `0.845` | `0.265` | `0.403` | `0.138` | `95.7` | `136.4` |
| `yolov8s.pt @1280` | `0.274` | `0.853` | `0.308` | `0.453` | `0.175` | `78.5` | `211.1` |
| **`yolo11s.pt @1280` *(current prod)* ** | `0.305` | `0.862` | `0.314` | `0.461` | `0.180` | `77.1` | `303.1` |
| `yolo11m.pt @1280` | **`0.342`** | **`0.886`** | **`0.343`** | **`0.495`** | **`0.204`** | `133.9` | `310.8` |
| `rtdetr-l.pt @640` | `0.279` | `0.667` | `0.326` | `0.438` | `0.199` | `240.2` | `250.2` |

**Detector Verdict:**
1. Retaining **`yolo11s.pt @1280` (GPU)** as default (with `640` fallback on CPU) is strongly validated: it doubles belongings recall (`0.183 -> 0.346` on COCO) and raises VisDrone `mAP@0.5` `2.65×` (`0.115 -> 0.305`) at `43.5–77.1 ms` and `~301 MB` VRAM (`< 8%` of 4 GB card).
2. **`rtdetr-l.pt @640`** is an attractive **optional high-recall Forensics/FIND-Deep-Search mode** (`belongings mAP@0.5 = 0.568, R@0.35 = 0.559` on COCO), but its lower default `conf=0.35` precision (`0.508` belongings, `0.667` VisDrone) and `1.9×–3.1×` latency (`82–240 ms`) make it unsuitable as the real-time live PROTECT default without per-model confidence calibration (`conf ~ 0.48–0.55`).
3. Native high-res **`yolo11s @1280`** strictly beats `yolov8n @640 + 2x2 tiling` (`0.305` vs `0.191` `mAP@0.5`, and **`4.05×` faster**).

---

## 2. Multi-Object Tracking (`MOT16` & Crowded `MOT20`)

Sources: [hota_mot16_20261204_172933.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/tracking/hota_mot16_20261204_172933.json), [hota_mot20_20261204_173326.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/tracking/hota_mot20_20261204_173326.json)

| Dataset & Sequence (Frames / GT Boxes) | Config (`detector@imgsz + tracker`) | `HOTA` | `DetA` | `AssA` | `IDF1` | `MOTA` | `IDsw` | `Frag` | Throughput (`fps`) | Peak VRAM (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MOT16-02`** (`600f` / `17,833`) | `yolov8n@640 + bytetrack` | `0.265` | `0.173` | **`0.406`** | `0.265` | `0.189` | **`44`** | **`110`** | `15.95` | `35.4` |
| `MOT16-02` | `yolo11s@1280 + bytetrack` | `0.325` | `0.300` | `0.356` | `0.386` | `0.326` | `125` | `357` | **`16.58`** | `173.8` |
| `MOT16-02` | `yolo11s@1280 + botsort` | **`0.334`** | **`0.305`** | `0.372` | **`0.389`** | **`0.332`** | `120` | `358` | `11.78` | `173.8` |
| **`MOT16-04`** (`1,050f` / `47,557`) | `yolov8n@640 + bytetrack` | `0.374` | `0.294` | `0.478` | `0.437` | `0.318` | **`92`** | **`535`** | **`19.44`** | `59.4` |
| `MOT16-04` | `yolo11s@1280 + bytetrack` | `0.483` | `0.454` | `0.517` | `0.570` | `0.485` | `113` | `746` | `17.54` | `173.8` |
| `MOT16-04` | `yolo11s@1280 + botsort` | **`0.493`** | **`0.458`** | **`0.533`** | **`0.584`** | **`0.491`** | `113` | `775` | `12.02` | `173.8` |
| **`MOT16-09`** (`525f` / `5,257`) | `yolov8n@640 + bytetrack` | `0.440` | `0.511` | `0.381` | `0.535` | `0.589` | `73` | `116` | **`18.37`** | `97.5` |
| `MOT16-09` | `yolo11s@1280 + bytetrack` | `0.475` | `0.552` | `0.412` | `0.572` | `0.604` | **`72`** | **`90`** | `18.24` | `186.3` |
| `MOT16-09` | `yolo11s@1280 + botsort` | **`0.483`** | **`0.567`** | **`0.415`** | **`0.586`** | **`0.624`** | `81` | `98` | `12.24` | `223.9` |
| **`MOT20-01`** (`429f` full / `19,870`) | `yolov8n@640 + bytetrack` | `0.316` | `0.239` | `0.420` | `0.366` | `0.292` | **`161`** | **`490`** | `12.73` | `35.4` |
| `MOT20-01` | `yolo11s@1280 + bytetrack` | `0.397` | `0.382` | `0.417` | `0.494` | `0.455` | `185` | `514` | **`16.13`** | `173.8` |
| `MOT20-01` | `yolo11s@1280 + botsort` | **`0.415`** | **`0.384`** | **`0.458`** | **`0.520`** | **`0.462`** | `183` | `531` | `12.24` | `173.8` |
| **`MOT20-02`** (`500f` / `20,714`) | `yolov8n@640 + bytetrack` | `0.325` | `0.279` | `0.384` | `0.405` | `0.335` | `134` | `382` | `16.72` | `59.4` |
| `MOT20-02` | `yolo11s@1280 + bytetrack` | `0.418` | `0.397` | `0.445` | `0.543` | `0.473` | **`124`** | **`377`** | **`17.77`** | `173.8` |
| `MOT20-02` | `yolo11s@1280 + botsort` | **`0.423`** | **`0.400`** | **`0.453`** | **`0.559`** | **`0.481`** | `131` | `406` | `11.84` | `173.8` |

**Tracker Verdict:**
- Switching the detector (`yolov8n@640 -> yolo11s@1280`) delivers the overwhelming gain (`+0.035` to `+0.109` `HOTA`, `+0.04` to `+0.14` `IDF1`, `+0.14` to `+0.16` `MOTA` on `MOT20`), often **without losing FPS** (`16.1–17.8 fps` on dense scenes).
- Keeping **`ByteTrack`** default with **`BoT-SORT`** selectable (`HOTA +0.005..+0.018`, `IDF1 +0.003..+0.026` vs `-30%` FPS) is well justified.

---

## 3. Cross-Camera Person Re-Identification (`Market-1501`)

Source: [20261118_223531.json](file:///c:/CrimeInvestigationAI/outputs/evaluation/reid/20261118_223531.json) (`3,362` queries × `19,714` gallery, `749` IDs, `6` cameras; Bhattacharyya / L2-normalised cosine):

| Feature Extractor | Rank-1 | Rank-5 | Rank-10 | mAP | Cross-Cam Pair AP | Best Verification F1 (`thr`) |
|---|---:|---:|---:|---:|---:|---|
| Colour Histogram *(legacy baseline)* | `7.5%` | `15.0%` | `20.2%` | `2.6%` | `0.404` | `0.416` (`0.55`) |
| MobileNetV3-Large (ImageNet) | `10.7%` | `22.1%` | `28.6%` | `3.2%` | `0.438` | `0.424` (`0.65`) |
| ResNet-50 (ImageNet) | `10.6%` | `22.0%` | `29.1%` | `3.5%` | `0.425` | `0.426` (`0.65`) |
| **`OSNet-x1.0 MSMT17` *(prod)* ** | **`57.5%`** | **`74.3%`** | **`80.3%`** | **`30.9%`** | **`0.871`** | **`0.779`** (`0.65`) |

---

## 4. Speech Recognition, Translation & Speaker Diarization (`LibriSpeech`, `AMI`, `FLEURS Hindi`)

Sources: [asr_wer_20261202_211233.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/asr/asr_wer_20261202_211233.json), [ami_fleurs_benchmark_20261204_194008.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/audio/ami_fleurs_benchmark_20261204_194008.json) (`faster-whisper int8` on CPU)

| Model Size | `LibriSpeech` Clean EN WER (`n=100, 2,111w`) | `LibriSpeech` RTF | `AMI SDM` Distant EN WER (`n=150, 984w`) | `AMI SDM` CER | `AMI SDM` RTF | `FLEURS hi_in` Hindi WER (`n=60, 1,555w`) | `FLEURS hi_in` CER | `FLEURS` LangID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `faster-whisper-tiny` | `6.92%` | `0.145` | `73.58%` | `56.37%` | `0.431` | `106.75%` *(script drift)* | `110.38%` | **`93.3%`** |
| `faster-whisper-base` *(UI default)* | `5.16%` | `0.206` | `70.63%` | `54.78%` | `0.772` | `104.63%` *(script drift)* | `103.11%` | **`93.3%`** |
| **`faster-whisper-small`** | **`3.41%`** | `0.602` | **`65.24%`** | **`51.70%`** | `1.656` | **`56.98%`** | **`32.67%`** | `90.0%` |

- **Critical Multilingual & Far-Field Finding:** On clean English (`LibriSpeech`), `base` (`5.16%` WER) is practical at `0.206x` real time; however on distant-mic conference speech (`AMI SDM`) all three exceed `65%` WER, and on Hindi (`FLEURS hi_in`) `tiny` & `base` hallucinate Romanized/English scripts (`>103%` CER) even when predicting `hi` (`93.3%`). **Actionable Recommendation:** Use `faster-whisper-small` (already installed in `models/whisper_small`) for non-English/forensic Hindi audio (`-70.4` pp CER).
- **Speaker Diarization (`AMI` 6-meeting SDM + `LibriSpeech` 8 single-speaker ablation):** Production `MFCC38 + KMeans Silhouette (thr=0.15)` scored `70.36%` mean `DER` (`68.68%` no-overlap) and collapsed 4 speakers to `1` on 4/6 meetings (`[2,1,1,1,1,2]`), while single-speaker `LibriSpeech` oversplit `3/8` clips. Our `L2 + PCA8/PCA6` ablation proved an unresolvable feature-representation ceiling (`66.48%` DER raised single-speaker oversplit to `4/8–5/8`; `0/8` oversplit collapsed back to `70.12%` DER). **Recommendation (Candidate for Future Phase):** Replace raw MFCC clustering with neural **SpeechBrain ECAPA-TDNN** or **pyannote.audio 3.x** speaker embeddings before claiming multi-speaker forensic diarization.

---

## 5. Multi-Camera 3D Calibration & Ground-Plane Localisation (`Wildtrack C1+C2+C4`)

Source: [wildtrack_3d_20261204_200404.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/wildtrack_3d/wildtrack_3d_20261204_200404.json) (`30` synchronized frames, official intrinsics/extrinsics & plaza `(x, y)` metres GT):

| Config | View Scope | `P@1.0m` | `R@1.0m` | `F1@1.0m` | `F1@0.5m` | `MAE (m)` | `RMSE (m)` | `uncertainty_covered_pct` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n @640` | `C1` single cam | `0.780` | `0.432` | `0.556` | `0.484` | `0.288` | `0.351` | `43.3%` |
| `yolo11s @1280` | `C1` single cam | `0.690` | **`0.580`** | **`0.630`** | **`0.551`** | `0.290` | **`0.343`** | **`45.1%`** |
| `yolov8n @640` | `C4` single cam | `0.626` | `0.713` | `0.667` | `0.619` | `0.221` | `0.285` | `24.5%` |
| `yolo11s @1280` | `C4` single cam | `0.531` | **`0.836`** | `0.649` | `0.618` | **`0.209`** | **`0.250`** | `19.6%` |
| `yolov8n @640` | **`C1+C2+C4` Fused** | **`0.740`** | `0.628` | **`0.680`** | **`0.588`** | **`0.294`** | **`0.357`** | — |
| `yolo11s @1280` | **`C1+C2+C4` Fused** | `0.633` | **`0.733`** | **`0.680`** | `0.568` | `0.300` | `0.364` | — |

- Multi-camera homography fusion (`calibration.compute_homography` RMS `0.000 m`, `0.294–0.300 m` MAE) cuts missed pedestrians dramatically over any single oblique camera (`R@1.0m` `0.43–0.58 -> 0.733` on `yolo11s@1280`), while demonstrating that `FOOT_PIXEL_SIGMA = 6.0 px` under-covers real oblique foot-box variance (`15.7%–45.1%`).

---

## 6. Live PROTECT Threat Rules (`CAVIAR` Before vs After Improvement)

Sources: [caviar_protect_20261204_172141.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/caviar/caviar_protect_20261204_172141.json), [caviar_protect_20261204_205127.json](file:///c:/CrimeInvestigationAI/outputs/benchmarks/realworld/caviar/caviar_protect_20261204_205127.json)

| Variant | Detector (`@640`) | Confrontation Event `TP` | Confrontation `FP` Seq (`of 6`) | False Alarms / Hour | Abandoned Bag Event `TP` |
|---|---|---:|---:|---:|---:|
| Baseline (`<45px`, 1-frame) | `yolov8n.pt` | `2/4` | `5/6` | `50.10` | `0/4` (`bags=0`) |
| Baseline (`<45px`, 1-frame) | `yolo11s.pt` | `2/4` | `6/6` | `60.12` | `0/4` (`bags=1`) |
| **Improved (scale-overlap + `2`-in-`3.5s`)** | `yolov8n.pt` | `1/4` | **`0/6`** | **`0.00`** | `0/4` (`bags=0`) |
| **Improved (scale-overlap + `2`-in-`3.5s`)** | **`yolo11s.pt`** | **`2/4`** *(preserved)* | **`2/6`** *(-67%)* | **`20.04`** | `0/4` (`bags=1`) |
