# TRACE-AI benchmark report

Only measured results are listed, each with its date, data and limits. Results were produced by
the scripts in `evaluation/` and stored under `outputs/evaluation/`, except the 2026-11-28
measurements, which come from this session's probes. "Synthetic" means generated data, not real
case material.

Hardware: AMD Ryzen 7, 16 GB RAM, NVIDIA RTX 3050 Laptop GPU (4 GB), Windows 11, Python 3.11.9,
torch 2.11.0+cu126, ultralytics 8.4.203.

## 1. Object detection (YOLOv8n)

| Item | Value |
|---|---|
| Measured | 2026-11-18 |
| Data | coco128: 128 general images with human COCO labels. **Not CCTV.** |
| Overall | precision 0.639, recall 0.537, F1 0.584, mAP50 0.608, mAP50-95 0.444 |
| Person | precision 0.816, recall 0.682, AP50 0.770 |
| Car | precision 0.784, recall 0.217, AP50 0.265 |

Limit: there is no labelled CCTV ground truth for FIND queries, so FIND precision and recall on
case footage are **not measured**.

## 2. Throughput (decode + YOLOv8n + ByteTrack on every frame, GPU)

| Item | Value |
|---|---|
| Measured | 2026-11-18, 4 case recordings, 3008 frames |
| Processing | 69.4 frames/s overall (57.6-75.0 per video, 1.9-2.5 x real time at 768x432) |
| Resources | peak GPU memory 36.6 MB, peak process RAM 1413 MB, model load 0.07 s |

## 3. Long recording, full forensic examination

| Item | Value |
|---|---|
| Measured | 2026-11-24, 5-minute 720p looped real clip (8991 frames) |
| Result | 126.6 s (71 frames/s), peak RAM 945 MB |

The loop points are real splices, so the assessment (POTENTIAL_TAMPERING) is expected; this
measures resource use. **10-, 30- and 60-minute recordings: not measured (no suitable footage).**

## 4. Video tampering detection (tamper lab)

| Item | Value |
|---|---|
| Measured | 2026-11-24, engine dfc-1.0, 5 case sources x 7 variants = 35 files |
| False alarms | 0/5 originals, 0/5 plain re-encodes |
| Detected (flagged) | deletion with a timestamp gap 5/5, foreign insertion 5/5, frozen segment 3/5, duplicated sequence 2/5, **deletion hidden by re-encoding 0/5** |
| Overall | detection rate 0.60, localisation rate 0.72 (±1 s) |

Limit: the variants are controlled edits of case videos; real-world manipulation is more varied.

## 5. Re-identification (appearance matching)

| Item | Value |
|---|---|
| Measured | 2026-11-18, Market-1501 test split (3362 queries, 19714 gallery, 6 cameras) |
| OSNet x1.0 (MSMT17 weights) | rank-1 0.575, mAP 0.309, pair AP 0.871, best F1 0.779 |
| Baselines | colour histogram rank-1 0.075; MobileNetV3 0.107; ResNet50 0.106 |

Limit: people only; domain shift to these cameras is not measured; similarity is a lead, never
identification.

## 6. Sound events (PANNs CNN14, glass breaking)

| Item | Value |
|---|---|
| Measured | 2026-11-24, ESC-50 subset (40 glass-breaking, 245 other) |
| Result | average precision 0.971; at the app threshold 0.30: precision 1.00, recall 0.775 |

Limit: gunshot-like detection is **not measured** (no gunshot class in ESC-50). The rule-based
labels in `acoustic_forensics` (door, impact, footstep, alarm, "gunshot or impulse") are not
validated and carry no confidence (2026-11-28).

## 7. Speech recognition with an investigator vocabulary (synthetic)

| Item | Value |
|---|---|
| Measured | 2026-11-28, 3 sentences from the Windows text-to-speech voice, Faster-Whisper tiny, CPU |
| Vocabulary terms recognised | 3/11 without the vocabulary, 10/11 with it |
| False insertions | 0 of 11 listed-but-unspoken terms appeared (each sentence run with another sentence's vocabulary) |
| Side effect | stray commas around boosted words |

Limit: synthetic voice, three sentences, tiny model. Word error rate on real recordings is **not
measured**.

## 8. GPU sharing (behaviour, synthetic)

2026-11-28: CCTV analysis and a FIND search started together. Old code: both on the GPU at once
(80/80 model calls on the GPU). New code: at most one GPU job at a time (40 GPU calls, 40 on the
CPU after a 0.2 s wait, set for the test). VRAM per real model is not yet measured.

## 9. 3D reconstruction compile

| Quality | Wall time | GLB size | Entities (rigged) |
|---|---|---|---|
| draft | 4.5 s | 0.26 MB | 4 (0) |
| standard | 13.0 s | 3.46 MB | 4 (4) |
| high | 14.1 s | 5.03 MB | 4 (4) |

Measured 2026-11-27 on one case camera. The Khronos glTF validator reported 0 errors and 16
warnings (known skinned-mesh hierarchy warnings).

## 10. Scenario evaluation (tracking and association)

A run on 2026-11-19 used investigator labels on 6 tracks across 4 cameras. **These labels were
entered by a scratch script during an earlier session, not by an investigator, so the results
are not reported as evidence of accuracy.** Re-label before using the scenario suite.

## 11. GPU memory behaviour (2026-11-28)

| Item | Value |
|---|---|
| Hardware | RTX 3050 Laptop GPU, 4096 MiB, driver 621.40, Windows 11 |
| Observation | A single CUDA allocation of twice the card's memory (about 8 GB) **succeeded**: the driver placed it in shared system memory instead of raising an out-of-memory error |
| Consequence | On this machine a true CUDA out-of-memory error may never occur. Oversized work becomes slow and uses system RAM instead. The free-memory check (`TRACE_AI_GPU_MIN_FREE_MB`, default 400) is the effective guard |
| Verified | The CPU-retry path works with a real `torch.OutOfMemoryError`, raised by PyTorch under a per-process memory cap (`tests/test_m3b_real_cuda_oom.py`) |

Not measured: how much slower a model runs once its memory spills into system RAM.

## 12. PROTECT soak test (simulation, 2026-11-28)

10-minute PROTECT simulation soak (2026-11-28 23:40-23:50, isolated temporary databases, RTX 3050, `m0/soak_protect.py`, data in `m0/soak_protect.json`): 587 chunks, 17 610 frames; frame rate steady (29.4 frames/s in the first quarter, 29.6 in the last); process memory 1351 MB at start, 1382-1402 MB in the second half (trend 0.12 MB/min, levelled off after the first minutes); GPU memory peaks at 60 MB per chunk and is released between chunks, even though YOLO is reloaded for every chunk; queue never above 0, 0 dropped frames. Recovery: an unreadable source marks the camera disconnected (`SIMULATION_FILE_UNREADABLE`) and the next good chunk reconnects it (reconnect count 1).

Not measured: physical RTSP cameras, network failures, runs longer than 10 minutes, alert accuracy.

## 13. FIND motion gating (2026-11-29)

Real footage (stored 5-minute 720p looped clip, query "person", every 5th frame, GPU): gating off 86.8 s, 1799 frames analysed, 666 sightings, first seen 2.17 s, last seen 299.97 s; gating on 34.1 s (2.5x faster), 738 analysed, 1061 unchanged frames skipped, 368 sightings, first seen 2.34 s, last seen 299.97 s. The clip's SHA-256 is unchanged; temporary databases were used.

Not measured: accuracy against labelled footage; small, brief objects (the stated risk).

---

## 14. Post-Upgrade Real-World Benchmark & Supplementary T07 Update (2026-12-02 / 2026-12-03)

Full protocol details and raw JSON outputs live in [TRACE_AI_REALWORLD_TEST_LEDGER.md](TRACE_AI_REALWORLD_TEST_LEDGER.md). Key post-`YOLO11s@1280` and post-`T07 Fix A+B` measurements (isolated DBs, RTX 3050 4 GB):

- **Detection & Tracking (`RW-01`..`RW-05`, `RW-20`):**
  - `VisDrone2019-DET-val` (`548` images): upgrading `YOLOv8n@640` → `YOLO11s@1280` raised overall `mAP50` `0.150 → 0.305` (`car` AP50 `0.373 → 0.626`, `person` AP50 `0.214 → 0.427`, `bus` `0.107 → 0.380`).
  - `MOT16-13` (`car`): `step=5` (`150` sampled frames) achieved `P=0.8372, R=0.5261, F1=0.6462` (`16/21` GT tracks, small `0.3297`, `18.5s`, `165.7 MB` VRAM) vs `step=1` (`300` continuous frames) **`P=0.8840, R=0.6953, F1=0.7784`** (`9/9` tracks `100%`, small `0.6595`, `20.69s`, `232.1 MB`). Reference-crop HSV similarity separated `TRK-9` (`0.6240`, `n=24`) from other cars (`0.2637`, `n=167`).
  - `MOT16-09` (`person`, `step=5`): `P=0.7229, R=0.6870, F1=0.7045` (`22/25` tracks). Distant elevated `MOT16-04` (`step=5`): `P=0.9111, R=0.6179, F1=0.7364`. Nighttime moving `MOT16-10` (`step=5`): raw `P=0.9154, R=0.4175, F1=0.5735` vs CLAHE `P=0.8974, R=0.4100, F1=0.5628` (raw retained).
- **Digital Forensics `T07` Continuity & `Fix A+B` Validation (`RW-10`, `RW-18`, `RW-19`):**
  - `tamper_lab` on `MOT16-02/05/09/13` (`28` clips): both v1 (`outputs/evaluation/forensics/20261203_165010.json`) and deployed `Fix A+B` (`outputs/evaluation/forensics/20261203_231531.json`) scored **`FPR=0.0` (`0/8`), `Detection=1.0` (`20/20`), `Localisation=1.0` (`20/20`)**, recovering `delete_reencoded` (`4/4` vs baseline `0/5`).
  - Independent `MOT16-04/10/11` v1 benchmark (`outputs/evaluation/forensics/t07_independent_20261203_215541.json`, `48` clips): Original T07 `FPR=0.0, Recall=0.3333 (6/18), F1=0.5000` vs T07-v1 **`0/27` (`0%`) single-camera FPs**, `2/3` hard-scene-cut FPs (`FPR=0.0667` incl. cuts), `Recall=0.8333 (15/18), Precision=0.8824, F1=0.8571`.
  - Supplementary 45-clip `Fix A+B` ablation (`outputs/evaluation/forensics/t07_supplementary_ablation_20261203_222529.json`): `FPR=0.0741 → 0.0370` (`0/24` single-cam & natural transitions; fixed `MOT16-10->11` cut FP), `Precision=0.8571 → 0.9286`, `Recall=0.6667 → 0.7222`, `F1=0.7500 → 0.8125`, `Localisation=0.6111 → 0.7222` (recovered both wide-shot `MOT16-04` `1.0s` & `0.5s` continuous deletions). Remaining boundaries: `MOT16-04->10` bitrate regime change (`T06`), `delete_around_scene_cut` (`1/3`), `MOT16-04` `freeze_1.5s`, and `0.5s` `MOT16-10/11` deletions.
- **Audio & Acoustic Real-World (`RW-02`, `RW-06`, `RW-12` — Model + Forensic Core):** Clean `LibriSpeech` WER `8.25%` (`base`) / `6.19%` (`small`), noisy `5 dB` `ESC-50` WER `5.15%` (`small`); `ESC-50` (`2,000` clips) `glass_breaking` AP `0.929`, `alarm` AP `0.975`; Audio UI Priority 6 remains to be interactively audited.
- **PROTECT (`RW-09`, `RW-21` — Simulation & Health Only):** `MOT16-09` `ZONE_INTRUSION` (`3` alerts, `10` suppressed, `0` empty-zone FP, `17.85s`) and `CROWD_SURGE` (`threshold=4` triggered on `9` people, `threshold=30` `0` FP); `CONFRONTATION` `0` FP on `80` crowded `MOT16-09` frames (real altercation unverified); `ABANDONED_OBJECT` unit-verified only; `blackout` (`TAMPER_SUSPECTED`), `freeze` (`DEGRADED`), queue drops (`2`), segment SHA-256 (`64` hex), peak VRAM `260.3 MB`, and `0` external deliveries (`SIMULATED` / `SIMULATION_SANDBOX`); physical RTSP **NOT EXECUTED**.
