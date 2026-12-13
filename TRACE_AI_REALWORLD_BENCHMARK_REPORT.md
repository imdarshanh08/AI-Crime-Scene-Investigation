# TRACE-AI Comprehensive Real-World & Derivative Benchmark Report

**Date:** `2026-12-04`  
**Environment:** `Windows 11` · `Ryzen 7` · `16 GB RAM` · `RTX 3050 4 GB` · `Python 3.11.9` · `PyTorch 2.11.0+cu126`  
**Evidence Separation Guarantee:** Genuine public dataset benchmarks (`DS-*` with external ground truth) are strictly separated from controlled manipulated derivatives (`T07`, `COCO ELA`, `Audio Splice`) and isolated automated/UI tests. All benchmarks ran cleanly with zero writes to production databases.

---

## 1. Executive Summary of Measured Real-World Capability

| Domain | Dataset & Scale | Headline Baseline | Headline Improved / Best Candidate | Primary Technical Lesson |
|---|---|---|---|---|
| **General & Belongings Detection (`FIND`)** | `COCO 2017 val` (`5,000` imgs, `36,781` boxes) | `yolov8n@640`: `mAP50=0.454`, Belongings **`R=0.183`** | **`yolo11s@1280`** (prod): `mAP50=0.563`, Belongings `mAP50=0.441, R=0.346` (`43.5ms`); `rtdetr-l@640`: `mAP50=0.681`, Belongings **`R=0.559`** (`82ms`) | `yolo11s@1280` nearly doubles belongings recall; tiny handheld bags still challenge single-pass 4 GB detectors. |
| **Small Aerial/Distant Detection** | `VisDrone2019-DET-val` (`548` imgs, `37,182` boxes) | `yolov8n@640`: `mAP50=0.115`, `small R=0.028` | **`yolo11s@1280`**: `mAP50=0.305` (`2.65×`), `small R=0.180` (`6.4×`, `77.1ms`, `303 MB`) | Native high-res inference strictly outperforms `2×2` tiling (`4×` faster, `+0.114 mAP50`). |
| **Pedestrian Tracking (`MOT16`)** | `MOT16-02/04/09` (`2,175` frames) | `yolov8n@640+BT`: `HOTA=0.265 / 0.374 / 0.440` | **`yolo11s@1280+BT`**: `HOTA=0.325 / 0.483 / 0.475` (`16.6–18.2 fps`); `BoT-SORT`: `+0.008–0.010` HOTA | Detector sensitivity drives `+0.11 HOTA` gain; ByteTrack stays optimal real-time default. |
| **Dense Crowd Tracking (`MOT20`)** | `MOT20-01` (`429f`) & `MOT20-02` (`500f`) | `yolov8n@640+BT`: `HOTA=0.316 / 0.325` | **`yolo11s@1280+BT`**: `HOTA=0.397 / 0.418`, `IDF1 +0.13`, `MOTA +0.16` (`16.1–17.8 fps`) | Maintains fast throughput even with `40,584` dense GT pedestrian instances. |
| **Cross-Camera Re-ID** | `Market-1501` (`3,362 × 19,714` crops, `6` cams) | `Colour Hist`: `Rank-1=7.5%`, `pair_AP=0.404` | **`OSNet-x1.0 MSMT17`**: **`Rank-1=57.5%`**, `R@10=80.3%`, `pair_AP=0.871` | OSNet decisively justifies cross-camera association over colour histograms (kept tentative per `C7`). |
| **Live Surveillance Threat Heuristics (`PROTECT`)** | `CAVIAR` (`10` `.mpg` sequences, `359.28 s`) | `yolo11s@640`: `Confront TP=2/4`, **`FP=6/6 (60.1/hr)`** | **`yolo11s` + Fix (`scale-overlap + 2/3.5s`)**: `TP=2/4`, **`FP=2/6 (20.04/hr, -67%)`**; `yolov8n`: **`0/6 (0.0/hr)`** | Persistence & height-scaled overlap cut FP by `67–100%`; `384x288` bag detection (`0/4`) stays size-limited. |
| **Multi-Camera 3D Projection** | `Wildtrack` (`C1,C2,C4 × 30` frames, XML GT) | Single cam `R@1m=0.432–0.580` | **`C1+C2+C4` Fused (`yolo11s@1280`)**: **`R@1m=0.733`**, `F1=0.680`, **`MAE=0.300m, RMSE=0.364m`** | Multi-view homography fusion eliminates single-camera blind spots at `~30 cm` plaza error. |
| **Speech Recognition & Hindi** | `LibriSpeech` (`100` utt), `AMI SDM` (`150` seg), `FLEURS hi_in` (`60` clips) | `base`: `5.16%` (Libri), `70.63%` (AMI), `104.63%` (Hindi) | **`small`**: **`3.41%`** (Libri), **`65.24%`** (AMI), **`56.98% WER / 32.67% CER`** (Hindi) | `tiny`/`base` hallucinate Latin/EN scripts on Hindi; `small` resolves Devanagari (`-70.4 pp CER`). |
| **Speaker Diarization** | `AMI SDM` (`6` meetings, `184 min`) | `MFCC38 + KMeans (0.15)`: **`70.36%` DER** (`k=1` on `4/6`) | PCA/L2 ablation confirmed `38D MFCC` ceiling (`0/8` 1-spk oversplit <-> `70.12%` DER) | Honest ceiling proof: neural speaker embeddings (`ECAPA-TDNN`/`pyannote`) needed for far-field audio. |
| **Acoustic Events (`PANNs CPU`)** | `ESC-50` (all `2,000` clips) | Baseline | **`glass_breaking` `AP=0.929 (FPR=0.0)`**, **`alarm` `AP=0.975 (FPR=0.0036)`** | Reliable on glass/alarms; gunshots/screams/explosions remain `NOT VERIFIABLE`. |
| **Video Tampering (`T07`)** | `MOT16-04/10/11` (`48` & `45` clips) + `MOT16-02/05/09/13` holdout (`28` clips) | Orig T07 `R=0.333`; `Fix A+B` `FPR=0.037, F1=0.813` | **`Fix A+B+C`**: suppl **`FPR=0.000 (0/27)`**, `F1=0.839`; holdout **`FPR=0.0, DET=1.0 (20/20), LOC=1.0`** | Co-located `T06`+`T07` scene-cut dedup cleanly achieves `0/27` FPs incl. hard cuts, pans & dissolves with `0` holdout loss. |
| **Image & Audio Forensics Screening** | `COCO` (`48` imgs), `LibriSpeech+ESC50` (`26` audio) | Conservative screening | **Image**: `FPR=0.0, P=1.0, R=0.50` (`Software+blur`); **Audio**: `FPR=0.0, P=1.0, R=0.50` (`zero 4/4, dup 4/4`) | Both maintain `0%` false-positive rate; tiny re-saved ELA patches & mid-speech splices remain undetected by design. |

---

## 2. Detailed Domain Breakdown & Error Analysis Notes

### 2.1 Detection (`COCO 2017 val` + `VisDrone2019-DET-val`)
- On `COCO 2017 val`, upgrading legacy `yolov8n@640` -> production `yolo11s@1280` increased overall `Recall@0.35` from `0.529` to `0.660` (`+2,035` True Positives across `5,000` images) and nearly doubled forensic belongings recall (`0.183 -> 0.346`).
- However, error inspection of missed COCO belongings confirms that tiny occluding items (`cell phone`, distant `backpack`/`handbag` < `32×32 px`) account for the majority of the remaining `65.4%` false negatives. `rtdetr-l@640` boosts belongings recall to `0.559` (`mAP50=0.568`), at higher latency (`82.0 ms/img`) and higher `FP` count at `conf=0.35` (`P=0.508` vs `0.683` for `yolo11s@640`).

### 2.2 Multi-Object Tracking (`MOT16` + Crowded `MOT20`)
- On crowded plaza scenes (`MOT20-01`: `19,870` GT boxes in `429` frames; `MOT20-02`: `20,714` GT boxes in `500` frames), `yolo11s@1280 + ByteTrack` lifted `HOTA` from `0.316` -> `0.397` (`MOT20-01`) and `0.325` -> `0.418` (`MOT20-02`), while improving `IDF1` (`+0.128` to `+0.138`) and processing faster (`16.1–17.8 fps`) than `BoT-SORT` (`11.8–12.2 fps`). Peak VRAM stayed safely bounded at `173.8–223.9 MB`.

### 2.3 PROTECT Real Surveillance (`CAVIAR CAVIARDATA1`, `10` Sequences)
- Baseline testing (`caviar_protect_20261204_172141.json`) revealed that fixed `<45 px` proximity triggered false confrontation alerts on **all 6 non-fighting sequences** under `yolo11s@640` (`60.12 FP/hr`).
- After implementing scale-aware overlap (`dist < 0.45 * avg_h` and `iou >= 0.02`) and `2`-in-`3.5s` temporal persistence (`caviar_protect_20261204_205127.json`), `CONFRONTATION` recall remained `2/4` (`Fight_RunAway1`, `Fight_OneManDown`) while non-fighting false-alarm sequences fell `67%` (`6/6 -> 2/6`, `20.04 FP/hr`) with `yolo11s` and `100%` (`5/6 -> 0/6`, `0.0 FP/hr`) with `yolov8n`.
- `Fight_Chase` & `Fight_RunAway2` involve dynamic pursuit/brief punches at wide separation without persistent overlap (`FN=2/4`); `LeftBag*`/`LeftBox` scored `0/4` because `384×288` resolution yields `<15 px` bag thumbnails (`0` to `1` detections across clips) and cardboard boxes fall outside COCO classes.

### 2.4 Calibrated Multi-Camera 3D Projection (`Wildtrack C1+C2+C4`)
- Using official Wildtrack OpenCV extrinsics & intrinsics to calibrate TRACE-AI's planar homographies (`0.000 m` RMS across 9 plaza grid points), single-camera `MAE` ranged from `0.209 m` (`C4`, near-overhead) to `0.372 m` (`C2`, oblique far-field). Fusing `C1+C2+C4` raised `Recall@1.0m` from `0.432–0.580` (`C1`) to `0.733` (`yolo11s@1280`) with `0.300 m MAE / 0.364 m RMSE`. `calibration.uncertainty_m()` at `FOOT_PIXEL_SIGMA = 6.0` enclosed `15.7%–45.1%` of matched world errors, quantifying perspective box-bottom variance for future improvement.

### 2.5 Audio Intelligence (`AMI`, `FLEURS Hindi`, `LibriSpeech`, `ESC-50`, Audio Splice)
- **AMI SDM Far-Field ASR (`150` segs):** Far-field reverberant speech remains substantially harder (`WER 73.58% tiny -> 70.63% base -> 65.24% small`) than clean studio speech (`LibriSpeech 6.92% -> 5.16% -> 3.41%`).
- **FLEURS Hindi (`60` clips + `20` EN translations):** Inspecting raw transcripts proved why `tiny` (`106.75% WER`) and `base` (`104.63% WER`) fail on Devanagari despite `93.3%` Language ID accuracy — both drift into Romanized transliteration (`"Kochi Arangu mein..."`) or spurious English output (`"Greenland was very close..."`). Switching to `faster-whisper-small` (`56.98% WER`, **`32.67% CER`**) restores Devanagari fidelity.
- **Audio Splice Screening (`26` clips):** `100%` detection & localisation on `digital_silence_drop` (`4/4`) and `copy_move_duplicate` (`4/4`) with `0/10` (`0%`) FPs on clean WAV and AAC re-encodes; `0/8` on tight mid-speech cross-speaker/noise splices lacking `>= 1.5 s` non-speech context (`check_noise_floor` conservatism prevents false alarms on fluctuating speech).

### 2.6 Video Tampering (`T07 Fix C`) & Image Forensics (`COCO` ELA)
- **T07 Supplementary `MOT16-04/10/11` (`45` clips, [t07_supplementary_ablation_20261204_210911.json](file:///c:/CrimeInvestigationAI/outputs/evaluation/forensics/t07_supplementary_ablation_20261204_210911.json)):** Deploying `Fix C` inside `services/forensics/examination.py:assess()` eliminated the final natural scene-cut false positive (`MOT16-04 -> MOT16-10`), moving overall performance from `FPR=0.0370, P=0.9286, R=0.7222, F1=0.8125` (`Fix A+B`) to **`FPR=0.0000 (0/27), Precision=1.0000, Recall=0.7222 (13/18), F1=0.8387, Localisation=0.7222`**.
- **T07 Holdout Verification `MOT16-02/05/09/13` (`28` clips, [tamper_lab_holdout_postfixC_20261204_212547.json](file:///c:/CrimeInvestigationAI/outputs/evaluation/forensics/tamper_lab_holdout_postfixC_20261204_212547.json)):** Confirmed **zero holdout regression**: **`FPR=0.0000` (`0/8`), `Detection Rate=1.0000` (`20/20`), `Localisation Rate=1.0000` (`20/20`)** across all 7 variants (`original`, `reencode`, `delete_reencoded`, `delete_timestamp_gap`, `insert_foreign`, `duplicate_sequence`, `freeze`).
- **COCO Image Forensics (`48` native/edited JPEGs):** Conservative global ELA + metadata checks yield `0.0%` FPR (`0/24`), `1.000` Precision, `0.500` Recall (`12/24`, detecting all EXIF-tagged edits), while `0/24` ELA-only on small re-saved splices; our localized block-contrast ablation rejected lower thresholds after causing `4/12` (`33.3%`) texture false positives on untouched camera JPEGs.
