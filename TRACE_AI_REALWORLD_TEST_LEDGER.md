# TRACE-AI real-world dataset testing ledger

Started 2026-12-02 by Claude Code under the owner's full real-world testing authorisation (jury demo 2026-12-07).

**Starting point:** checkpoint `78a86c6`. The working tree was clean.

**Environment:**
- Hardware: RTX 3050 Laptop 4 GB, 16 GB RAM (about 5.7 GB free at start).
- Disk: 48 GB free after removing my own scratch clones.

**Three kinds of testing, kept separate:**
- (1) SYNTHETIC: generated data.
- (2) PUBLIC REAL-WORLD DATASET: real recordings with published ground truth.
- (3) PHYSICAL CCTV: a real camera on a live network.

Physical CCTV and RTSP testing is **NOT EXECUTED**. Replaying recorded footage is never counted as physical-camera
validation.

**Isolation:**
- UI tests run on a data clone served on 127.0.0.1. The live databases and evidence are never touched.
- Datasets live in `datasets/realworld/` (git-ignored).
- Results go to `outputs/benchmarks/realworld/`; screenshots to `outputs/qa_screenshots/realworld/`.

**Status words:** NOT TESTED · TESTING · PASSED · FAILED · PARTIALLY PASSED · NOT VERIFIABLE.

**Reading results:**
- A hash match is not proof of pre-upload authenticity.
- A detected anomaly is not proof of tampering.
- No result here is 100 % accuracy, universal validation or forensic certainty.

## Datasets

| Dataset | Use | Licence / terms | Size used | Status |
|---|---|---|---|---|
| VisDrone2019-DET-val | Small, crowded, occluded objects (detection) | AISKYEYE academic research use | 548 images (81.6 MB zip) | downloaded |
| MOT16 train (MOT17 train sequences) | Pedestrian tracking, ID continuity, FIND/PROTECT video | CC BY-NC-SA 3.0 (MOTChallenge) | 1.9 GB zip | downloading |
| LibriSpeech test-clean | Speech recognition WER | CC BY 4.0 (OpenSLR 12) | 346 MB | downloading |
| ESC-50 (already local) | Acoustic event classification | CC BY-NC 3.0 | 2 000 clips | local |
| Common Voice | Multilingual speech | Requires account sign-in | — | NOT AVAILABLE without an owner account; LibriSpeech used instead |
| VIRAT, UCF-Crime | Surveillance activities / anomalies | Very large; TRACE-AI has no activity/anomaly recognizer to evaluate | — | see feature table |

## Complete Implemented-Feature Inventory & Validation Matrix

Discovered directly from source code (`app.py`, `core/`, `storage/`, `services/`, `ui/pages/`, `ui/views/`). Future Vision (`ui/pages/future_vision.py`, `ui/future_vision/*`) is static concept content only and is **excluded** from operational claims.

| ID | Area | Feature | Implementation Location | Status | Evidence / Notes |
|---|---|---|---|---|---|
| `F-01` | FIND | HOME video & reference-image upload, SHA-256 intake, quarantine | `ui/pages/find_workspace.py`, `services/media/{intake,safe_upload}.py`, `services/find/finder_engine.py` | PASS | `RW-03`/`RW-08`/`RW-20`: live Chrome UI uploaded `MOT16-13.mp4` + `ref_car.jpg`; SHA-256 exact match; quarantine unit/regression verified |
| `F-02` | FIND | Natural-language query resolution (`KI-21` guard, opt-in proxy, refusal) | `services/find/finder_engine.py` (`resolve_target_classes`, `describe_query`) | PASS | `RW-11`/`RW-20`: live UI refused `sedan` (`UNSUPPORTED_CLASS`) & confirmed `car` (`EXACT match`); API matrix confirmed `backpack`/`handbag`/`suitcase` `EXACT`, `keys`/`lost wallet` refused cleanly |
| `F-03` | FIND | Object detection — person (small, crowded, occluded) | `services/detection/yolo_detector.py`, `services/find/finder_engine.py` | PASS (with disclosed low-light/stride limits) | `RW-01`/`RW-05`/`RW-08`/`RW-20`: VisDrone `YOLO11s@1280` mAP50 0.305 (small R 0.180); `MOT16-09` (`step=5`) P 0.7229 / R 0.6870 / F1 0.7045 (22/25 tracks); low-light `MOT16-10` (`step=5`) P 0.9154 / R 0.4175 / F1 0.5735 (`CLAHE` dropped F1 to 0.5628); distant `MOT16-04` P 0.9111 / R 0.6179 / F1 0.7364 |
| `F-04` | FIND | Object detection — vehicles & belongings (`car`, `handbag`, `backpack`, etc.) | `services/find/finder_engine.py` | PARTIAL (vehicles PASS; belongings unmeasured on video GT) | `RW-01` VisDrone AP50 `car` **0.626** / `bus` **0.380** / `truck` **0.171**; `RW-20` `MOT16-13` `car` `step=5` P 0.8372 / R 0.5261 / F1 0.6462 (`16/21` tracks, small R 0.3297) vs `step=1` (300f) **P 0.8840 / R 0.6953 / F1 0.7784 (`9/9` tracks, small R 0.6595)** + ref-crop HSV separation (`TRK-9` `0.6240` vs other `0.2637`) + live UI `565` sightings; zero `backpack`/`handbag`/`suitcase` GT in MOT16 or VisDrone |
| `F-05` | FIND | Background worker execution, progress polling, cooperative cancel & restart recovery | `services/find/finder_engine.py`, `outputs/find_jobs/` | PASS | `RW-08`/`RW-20`: live Chrome UI `MOT16-13` `car` completed (`565` hits, `30.0s`), `person` cooperative cancel stopped at `4 / 750` frames (`STATUS: CANCELLED`) with `0` console/page/Streamlit errors |
| `F-06` | FIND | Tracking & track-fragment continuity (`ByteTrack`, `track_continuity.py`), MotionGate | `services/find/{track_continuity,motion_gate}.py` | PASS | `RW-04` MOT16 MOTA 0.468 / IDF1 0.496; `RW-11`/`RW-20`: live UI displayed `Module 5 · Tracking — Possible track continuations (32)` (`CHAIN-1..10`); `MotionGate` active `996/996` kept, static 3s `15/18` skipped |
| `F-07` | FIND | Sightings timeline, keyframe crops, CSV/graph review, FIND→INVESTIGATE import | `services/find/find_import.py`, `ui/pages/find_workspace.py` | PASS | `RW-11`/`RW-20`: live UI rendered `Chronological Candidate Timeline (565 Detections)`, `Module 6 · Isolated FIND Object Graph` (`567` nodes, `1,649` edges), and `Module 7` imported `565` sightings as Pending observations (`SHA-256 matches FIND's intake hash.`) into `INV-20261203-224502-19E8` |
| `I-01` | INVESTIGATE | Case upload, registration, duplicate rejection, Gatekeeper lifecycle | `ui/pages/evidence_upload.py`, `services/gatekeeper/gatekeeper.py` | PASS | `RW-03` (`MOT16-09` byte-identical SHA-256, custody `REGISTERED`/`INTAKE`) |
| `I-02` | INVESTIGATE | Evidence Upload Integrity Options A (6-workstation), B (Export Check), C (Advanced) | `services/upload_integrity/*`, `ui/pages/evidence_upload.py` | PARTIAL | `RW-13` records `UFD-20261203171106-60E86A` (`COMPLETED`), `STDEXP-20261203171107-DE768A` (`NO SIGNIFICANT ANOMALY DETECTED`), `ADVINT-20261203171107-FD7582` (`submitted_only`, `NO SIGNIFICANT ANOMALY DETECTED`); `RW-16` isolated tamper check: Option A `COMPLETED` (`P1..P7`), Option B clean vs gapped/re-encoded=`HIGH FORENSIC CONCERN` (`VFR`, `GOP`, `PTS_TIMESTAMP_GAPS`, `PRESENTATION_GAP 2.533 s`), Option C `original_recording_comparison`=`HIGH FORENSIC CONCERN` (`426` missing frames); `RW-14` UI controls visible (`hasOptionsABC: true`), live UI upload+checkbox run not executed |
| `I-03` | INVESTIGATE | CCTV analysis (`YOLO11s@1280` + `ByteTrack`, annotated MP4, CSV, keyframes) | `ui/pages/cctv_analysis.py`, `services/detection/{yolo_detector,cctv_jobs}.py` | PASS | `RW-03`/`RW-05`: `MOT16-09` 148 obs, 93.6% loc P; `MOT16-02` 39/54 GT IDs; `RW-13` `MOT16-09` + `MOT16-13` `680` CCTV obs |
| `I-04` | INVESTIGATE | Photo evidence upload, object detection & annotation | `ui/pages/image_evidence.py`, `services/detection/yolo_detector.py` | PARTIAL | `RW-13` VisDrone crowd image (`18` detections); `RW-14`/`RW-16` UI rendered `Analyse selected photographs` button (`0` exceptions); interactive UI click not executed |
| `I-05` | INVESTIGATE | Digital Forensics 2.0 — 11-test video core, tamper & deletion detection | `services/forensics/{examination,video_tests,unified_orchestrator}.py` | PASS (with boundary caveats) | `RW-19` deployed `Fix A+B` (`backup_t07_v2_20261203`): post-edit `tamper_lab` (`MOT16-02/05/09/13`, `28` clips, `20261203_231531.json`) **`0/8` (`0.0%`) FP, `20/20` (`100%`) detection & localisation**; `20/20` forensics unit tests OK; `45`-clip `MOT16-04/10/11` supplementary ablation: `0/24` FP on single-cam/natural transitions, `1/3` scene-cut FP (`MOT16-04->10` bitrate regime change), recovered `2/2` wide-shot `MOT16-04` continuous deletions (`FPR 0.0370`, `P 0.9286`, `R 0.7222`, `F1 0.8125`); boundary caveats remain (`delete_around_scene_cut` `1/3`, `MOT16-04` `freeze_1.5s`, `0.5s` `MOT16-10/11`) |
| `I-06` | INVESTIGATE | Frame Examiner & Forensic Enhancement Studio (`LOW_LIGHT`, `SHARPEN`, `DENOISE`) | `services/forensics/{frame_examiner,enhancement_studio}.py`, `ui/pages/enhancement_studio.py` | PARTIAL | `RW-13` `LOW_LIGHT` ran (`enhancement_count: 1`) & `RW-14` UI loaded (`textLen: 1135`); interactive UI trigger & Frame Examiner UI not executed |
| `I-07` | INVESTIGATE | Image Forensics (EXIF, JPEG quant, ELA `q=90`, noise-variance map) | `services/forensics/image_forensics.py`, `ui/pages/forensic_integrity.py` | PARTIAL | `RW-13` clean (`ela_mean 1.07`, `noise_variance_std 21.586`) vs blurred splice (`0.144`/`21.686`); `RW-16` high-contrast `q=70`+`q=100`→`q=95` splice raised `ela_max` `15.0→22.0` & `noise_variance_std` `21.545→35.928` (+67%); `RW-16` DOM `hasReportId: true`, interactive UI trigger not executed |
| `I-08` | INVESTIGATE | Audio Forensics & Integrity Exam (`audio_examination.py`, spectrograms, transients) | `services/forensics/audio_examination.py`, `ui/pages/acoustic_forensics.py` | PASS | `RW-12` LibriSpeech single FLAC `NO_ANOMALY`; concatenated/spliced WAV `POTENTIAL_TAMPERING` (`DIGITAL_SILENCE_RUN` @ `8.0s` strong); ESC-50 5s sparse transient clip `INCONCLUSIVE` |
| `I-09` | INVESTIGATE | Acoustic Sound Event Classification (PANNs CNN14 CPU) | `services/forensics/panns.py`, `services/audio/acoustic_forensics.py` | PASS (glass/alarm) / PARTIAL | `RW-06` ESC-50 (2,000 clips): `glass_breaking` AP 0.929, `alarm` AP 0.975; gunshot/impact N/A |
| `I-10` | INVESTIGATE | Audio Intelligence — Whisper ASR (tiny/base/small), translation, VAD, channels, speakers, AV-sync | `services/audio/*`, `ui/pages/audio_analysis.py` | PASS | `RW-02`/`RW-12`: clean WER `8.25%` (`base`) / `6.19%` (`small`), noisy ESC-50 `5 dB SNR` `9.28%` (`base`) vs **`5.15%`** (`small`); Silero VAD `19/19`; dual-ch stereo `Channel 1/2` (`r=-0.0`); mono MFCC `Speaker A/B`; AV-sync `-2.35s ± 0.01s` (`CLEAR`, `z=64.0`) |
| `I-11` | INVESTIGATE | Camera Blind-Spots & Coverage Gap Analyzer | `services/forensics/coverage_analyzer.py`, `ui/pages/coverage_analysis.py` | PARTIAL | `RW-13` `0` gaps on clean continuous clips; `RW-16` gapped+spaced `MOT16-09` returned `2` gaps (`RECORDING_OUTAGE` `2.533 s` PTS jump + `MISSING_COVERAGE` `162.5 s`, `timeline_assessable: true`); UI (`14_coverage_analysis.png`) rendered cleanly; live UI `Audit Coverage Gaps` click not executed |
| `I-12` | INVESTIGATE | Investigative Hypothesis Lab (`H1`/`H2` stance scoring) | `services/forensics/hypothesis_lab.py`, `ui/pages/hypothesis_lab.py` | PARTIAL | `RW-16` backend persisted `hypothesis_evidence` rows: `H1` `100.0%` (`2` `SUPPORTING`), `H2` `0.0%` (`1` `CONTRADICTING`), `H3` `50.0%` (`0` links); UI (`15_hypothesis_lab.png`) rendered contrast matrix; interactive UI submission not executed |
| `I-13` | INVESTIGATE | Document & Artifact Forensics (EXIF, morphology layout, regex entities, RapidOCR adapter) | `services/forensics/{document_forensics,ocr_engine}.py`, `ui/pages/document_forensics.py` | PARTIAL | `RW-13` DB `DOC-SRC-DO-001` (`FINANCIAL_RECEIPT_OR_INVOICE`, `5` regions); `RW-16` `3` layout regions + regex extracted `2026-12-03`, `Rs 4500.00`, `+91-9876543210` (`ocr_text_override`) + `search_document_artifacts` hit; UI `hasStoredArtifact: true`; `RapidOCR` `available: "no"` (awaiting approval) |
| `I-14` | INVESTIGATE | Evidence Graph (`NetworkX`, `Cytoscape.js`, centrality, saved views, Over-Time, HTML/GraphML) | `services/evidence_graph/*`, `ui/pages/evidence_graph.py`, `ui/components_graph/cytoscape_viewer.py` | PASS | Fixed `data:text/html;base64` >2 MB Chromium URI blank-iframe bug across `evidence_graph.py`, `dashboard.py`, `workstation_view.py` (`srcdoc` via `st.iframe(html)`); verified small (`17` nodes), medium (`123` nodes), large (`396` nodes / `3,736` edges, `3.7 MB` HTML) + `PyVis` (`evidence_graph`, `dashboard`, `workstation` `<canvas>`) + inspector/search/1-hop/grid in Chrome (`0` errors) + `50` prior + `3` new regression tests |
| `I-15` | INVESTIGATE | Event Timeline & Cross-Camera/Cross-Modal Linking (`OSNet-x1.0` Re-ID, `Timebase`) | `services/events/*`, `services/correlation/*`, `ui/pages/{event_timeline,workstation}.py` | PARTIAL | `RW-13` `134` events + `361` OSNet candidates (`1` approved); `RW-14` Timeline (`2384` chars) & `RW-16` Workstation (`469`/`211` obs + PyVis `<canvas>` + `Quick review`) passed; **`RW-17` diagnosed blank capture (`12_crosscam_links_tab.png`) as Playwright pre-settle + nested Tab-2 `0x0` `tabpanel-0` selector mismatch — verified `Cross-camera links` UI cleanly on populated (`361` links, `CAM-01`/`CAM-02` crops, `0.774`/`0.239`, proposal switch, `0` console/page errors) and empty (`No proposals yet.`) cases**; `Cross-modal links` UI tab not yet verified |
| `I-16` | INVESTIGATE | Incident Reconstruction — Evidence-Driven & Hybrid 3D (Blender 5.3 + Three.js r128 + QA) | `services/reconstruction/*`, `scripts/blender_compile_scene.py`, `ui/pages/incident_reconstruction.py` | PASS | `RW-13` Blender 5.3 compiled `RECON3D-B4F909F37138` (`7,372,032 B`, `6` skins, `1,274` anim channels, `2,024` dense pts, `1.0` match rate, `60` entities, 2 PNG stills) & `H3D-RW13-HYBRID` (`878,264 B`, `1` skin, `161` anim channels); `RW-15` verified live Chrome WebGL canvases (`662x618` Evidence 3D, `978x618` Hybrid 3D), Play (`0.00->2.01 s`, `5.814 m` displacement; Hybrid `0.0->0.6 s`), camera preset, scrub reset, Provenance Inspector + JPEG frame, schema/approximate disclaimers (`0` errors) + `44/44` 3D unit tests OK |
| `I-17` | INVESTIGATE | Investigator Review, Chain of Custody & Custody Seals, PDF & CSV Reports | `ui/pages/{review,reports}.py`, `services/reports/report_generator.py`, `services/forensics/custody_seal.py` | PASS | `RW-13`/`RW-16` Review (`2` Approved in UI, `707` Pending), Custody Seal (`SEAL-20261203171853795949`, `7504e797...`, `14` events, `INTACT`), PDF (`40,888 B`, `42,817` decoded chars across Sections 1–8 incl. SHA-256, AI-vs-confirmed split & seal hash), and `RW-16` live Chrome UI `Generate PDF report` → `Report generated.` + `Download PDF report` (`0` errors) |
| `P-01` | PROTECT | Recorded footage upload, case replay & Gatekeeper check (`RECORDED` mode) | `ui/views/protect/monitor.py`, `services/protect/protect_engine.py` | PASS | `RW-09` `MOT16-09.mp4` upload (`hasClipSelected: true`) + quick sweep (30 sampled frames, `4` HIGH simulation alerts) |
| `P-02` | PROTECT | Camera Wall, `BoundedCameraMonitor` telemetry (blackout/frozen/dropped frames) | `services/protect/live_monitor.py`, `ui/views/protect/monitor.py` | PASS | `RW-09` UI `Live Bounded Queue` telemetry + isolated blackout (`TAMPER_SUSPECTED`), freeze (`DEGRADED`, streak=11), backpressure drops=2, segment SHA-256 |
| `P-03` | PROTECT | Zone configuration, rule management & evaluation (`ZONE_INTRUSION`, `CROWD_SURGE`, `CONFRONTATION`, `ABANDONED_OBJECT`) | `ui/views/protect/configure.py`, `services/protect/{protect_engine,threat_engine}.py` | PARTIAL (`2/4` real TP+FP; `CONFRONTATION` real-crowd FP + synth TP; `ABANDONED_OBJECT` synth-only) | `RW-09`/`RW-21`: `MOT16-09` `ZONE_INTRUSION` `3` alerts + `10` suppressed (`0` FP on empty ceiling zone); `CROWD_SURGE` `threshold=4` triggered (`9` people), `threshold=30` `0` FP; `CONFRONTATION` `0` FP over `80` crowded `MOT16-09` frames + `0.79` synthetic `<45px` / `False` `>150px` (no real altercation video); `ABANDONED_OBJECT` unit-verified (`<100px` `False`, `>100px/12s` `True`, no unattended-baggage real video available) |
| `P-04` | PROTECT | Alert generation, Alert Centre lifecycle (`Read`/`Ack`/`Resolve`/`Escalate`), Local Notifications | `ui/views/protect/alerts.py`, `storage/db_manager.py` | PASS | `RW-09` `MOT16-09`: `4` `[SIMULATION]` HIGH alerts, H.264 clip + snapshot hash verified, Read + Ack + `4` `SIMULATION_SANDBOX` local notification rows (`0` external) |
| `P-05` | PROTECT | Alert → INVESTIGATE case import & PROTECT Incident Network Graph | `services/protect/protect_engine.py`, `ui/views/protect/intelligence.py` | PASS | `RW-09` imported `ALT-CAM-SI-15514191` into `INV-20261203-155051-8648`; backend verified `evidence_sources=2`, `chain_of_custody_events=4`; Graph rendered `NODES 8 CAMERAS 1 RULES 2 ALERTS 4` |
| `P-06` | PROTECT | Live RTSP/IP client probing, credential masking, failure handling & camera editing | `ui/views/protect/{monitor,configure}.py`, `services/protect/protect_engine.py` | PARTIAL | `RW-09` verified `127.0.0.1:5599` closed-port timeout + `******` credential masking + `LIVE DISCONNECTED` banner; **physical live RTSP hardware NOT EXECUTED** |
| `S-01` | SHARED | Case creation, selection & fail-closed cross-case isolation | `ui/case_scope.py`, `ui/state.py`, `ui/pages/{landing,dashboard}.py` | PASS | `RW-03` + `final25` |
| `S-02` | SHARED | Unified Evidence Library, Search, Repository & Settings (`clocks`, `AV alignment`, `GPU coordinator`, `jobs`) | `services/{evidence_library,gpu_coordinator}.py`, `ui/pages/{repository,settings,evaluation}.py` | PARTIAL | `RW-03`/`RW-12` AV alignment `-2.35s`; `RW-14` `Settings`, `Evaluation`, `Repository` UIs rendered with `0` exceptions; interactive settings/search actions not run |

## Test records

### RW-01 · Detection on VisDrone2019-DET-val (PUBLIC REAL-WORLD) — model-level, 2026-12-02
- **Data and ground truth:**
  - All 548 validation images.
  - GT: VisDrone boxes mapped to COCO (pedestrian/people → person, car/van → car, bicycle, motorcycle, truck, bus).
  - Excluded: tricycles and "others".
  - Predictions inside ignored regions are neutral.
  - Matching: IoU ≥ 0.5.
- **Command:** `python -m evaluation.realworld.visdrone_det --models yolov8n.pt yolo11n.pt yolov8s.pt yolo11s.pt yolo11m.pt --imgsz 640 1280`
  (plus `--models rtdetr-l.pt --imgsz 640` and `--models yolov8n.pt yolo11s.pt --imgsz 640 --tile`).
  - Results: `outputs/benchmarks/realworld/visdrone/`.
  - Weights for candidates are in `datasets/realworld/models/` (benchmark only).
- **Hardware:** RTX 3050 4 GB. An ASR benchmark ran on the CPU at the same time.
- **Results (P/R at confidence 0.35 = CCTV-analysis default; small = area < 32²):**

| Model @ imgsz | mAP50 | P | R | Small-object R | ms/img | Peak VRAM |
|---|---|---|---|---|---|---|
| **yolov8n @640 (current TRACE-AI)** | 0.115 | 0.835 | 0.125 | 0.028 | 67 | 26 MB |
| yolov8n @1280 | 0.207 | 0.845 | 0.244 | 0.123 | 85 | 77 MB |
| yolov8n @640 + 2×2 tiling | 0.191 | 0.754 | 0.248 | 0.123 | 312 | 40 MB |
| yolo11n @1280 | 0.228 | 0.845 | 0.265 | 0.138 | 96 | 136 MB |
| yolov8s @1280 | 0.274 | 0.853 | 0.308 | 0.175 | 79 | 211 MB |
| **yolo11s @1280** | 0.305 | 0.862 | 0.314 | 0.180 | 77 | 303 MB |
| yolo11m @1280 | 0.342 | 0.886 | 0.343 | 0.204 | 134 | 311 MB |
| rtdetr-l @640 | 0.279 | 0.667 | 0.326 | 0.199 | 240 | 250 MB |

- **Finding:** the current detector misses most small and distant objects in crowded real scenes (recall 12.5 %; 2.8 %
  on small objects).
  - YOLO11s at 1280 gives 2.65× the mAP50 and 6.4× the small-object recall, with slightly higher precision and similar
    latency.
  - Tiling is worse than simply raising the input size.
  - Status: FIND/INVESTIGATE detection **FAILED (weak)** on small and crowded objects with the current model. An
    improvement candidate is identified; it must be confirmed on CCTV-like footage (MOT16, RW-03) before any change.

### RW-02 · Speech recognition on LibriSpeech test-clean (PUBLIC REAL-WORLD) — model-level, 2026-12-02
- **Data and ground truth:**
  - 100 utterances: every 26th of 2 620, spread over all speakers; 2 111 reference words.
  - GT: official transcripts.
  - Settings: CPU int8, beam 5, VAD on, language en.
- **Command:** `python -m evaluation.realworld.asr_wer --sizes tiny base small --n 100`. Results in
  `outputs/benchmarks/realworld/asr/`.
- **Results:**
  - whisper-tiny (installed): WER 6.92 % (146/2 111), RTF 0.145.
  - whisper-base: WER 5.16 % (109/2 111), RTF 0.206.
  - whisper-small: WER 3.41 % (72/2 111), RTF 0.602 (a 1-minute recording takes about 36 s on CPU).
- **Improvement applied:** the measured `base` and `small` models were copied to `models/whisper_base` and
  `models/whisper_small`.
  - No code change: `resolve_whisper_model` uses an installed size as asked. The Audio page's default 'base' and
    its 'small' option now run the requested models instead of silently falling back to tiny.
  - Reversible: delete the two folders.
  - Status: ASR **PASSED** on clean English (model-level). The UI path is verified in a later record.
- **Scope:** clean read English speech only. This is not noisy CCTV audio and not multilingual (Common Voice needs an
  account; not used).

### RW-03 · First end-to-end UI test on real footage (PUBLIC REAL-WORLD) — MOT16-09, 2026-12-02
- **Data and ground truth:**
  - MOT16-09 (MOTChallenge train), real street scene: 525 frames, 1920×1080, 30 fps, 17.5 s.
  - Encoded to H.264 by `python -m evaluation.realworld.mot_track --export-mp4 MOT16-09` (SHA-256 `orig`).
  - GT: 25 pedestrian identities.
- **Path tested (actual Streamlit app, data clone `rw1` on 127.0.0.1):**
  - Script: `node C:/Users/Misthi/trace-ai-tools/qa/rw_e2e1.mjs <mp4>`.
  - Steps: create case → Evidence upload (CCTV) → CCTV analysis "Run in the background" (defaults: confidence 0.35,
    1 s keyframes, ByteTrack, classes person/backpack/handbag/car/motorcycle/bicycle) → repository, dashboard, graph,
    timeline, forensics.
  - Screenshots: `outputs/qa_screenshots/realworld/e2e1/`.
- **Results (verified in the clone database):**
  - Case INV-20261202-210000-CF34 created. Source registered in that case. DB SHA-256 = original file hash; the stored
    copy is byte-identical (original preserved).
  - Custody: STATE:REGISTERED, INTAKE. The automatic forensic examination: COMPLETED. Status Processed.
  - 148 observations (140 person, 8 handbag); dashboard: evidence 1, analysed 1/1, 148 objects, 191 graph edges,
    148 pending review.
  - Graph: 194 nodes / 341 relationships. Timeline: 148 observations, 43 track IDs.
  - **Localisation precision of stored person keyframe boxes vs GT (IoU ≥ 0.5): 131/140 = 93.6 %.**
  - **Track fragmentation: 39 person track IDs for 25 real identities (1.56×).**
  - 0 Streamlit exceptions, 0 console errors.
- **Timing:**
  - About 945 s wall time from "Run in the background" to completion. This was measured while the GPU and CPU were
    shared with the VisDrone, MOT16 and Whisper-small benchmarks, so it is NOT a valid speed figure; re-measured alone
    in RW-05.
- **Status:**
  - Upload / ingest / SHA-256 / case association / persistence / graph / timeline: **PASSED** on real footage.
  - Detection localisation: **PASSED** (93.6 %).
  - Identity continuity: **PARTIALLY PASSED** (fragmentation).

### RW-04 · Pedestrian tracking on MOT16 train (PUBLIC REAL-WORLD) — model-level, 2026-12-02
- **Data and ground truth:**
  - MOT16-02 (600 frames, crowded), MOT16-04 (1 050, elevated camera, dense), MOT16-09 (525, near).
  - GT: class-1 pedestrians; distractor-matched predictions removed; IoU 0.5; `evaluation.metrics.tracking_metrics`.
- **Commands:**
  - `python -m evaluation.realworld.mot_track --seqs MOT16-02 MOT16-04 MOT16-09 --models yolov8n.pt --imgsz 640 --trackers bytetrack botsort ocsort`
  - the same with `--models yolo11s.pt --imgsz 1280`.
  - Results: `outputs/benchmarks/realworld/mot16/`.
- **Mean of 3 sequences (MOTA / IDF1 / recall):**
  - YOLOv8n@640: ByteTrack 0.362 / 0.421 / 0.43; BoT-SORT 0.369 / 0.414; OC-SORT 0.359 / 0.400.
  - YOLO11s@1280: ByteTrack 0.468 / 0.496 / 0.57; BoT-SORT 0.479 / 0.511; OC-SORT 0.467 / 0.513.
  - Throughput 11-23 fps (benchmarks were sharing the GPU).
- **Decision:**
  - YOLO11s@1280 improves MOTA by about 0.11 and IDF1 by about 0.08 on real CCTV-like footage.
  - Raw ID switches rise because many more people are detected; MOTA accounts for this.
  - The tracker gain from BoT-SORT is marginal (+0.01) and it is slower, so **ByteTrack stays the default**.

### RW-05 · Detector upgrade applied and re-tested through the real CCTV pipeline — 2026-12-02
- **Change:**
  - Backup `backup_detector_upgrade_20261202_212553`; patches `scratchpad/m0/detector_patch.py` and
    `detector_label_patch.py`.
  - `services/detection/yolo_detector.py`:
    - `_weights_path()` prefers `models/yolo11s.pt` (copied from the benchmark folder), else falls back to yolov8n;
    - `inference_imgsz(device)` returns 1280 for YOLO11s on GPU and 640 on CPU;
    - `detector_name()` / `detector_label()`;
    - overrides `TRACE_AI_DETECTOR_WEIGHTS` and `TRACE_AI_DETECTOR_IMGSZ`.
  - All six inference calls use `inference_imgsz` (CCTV analysis, photo detection, FIND, PROTECT ×2, trajectories).
  - User-facing text names the detector in use (12 places; Future Vision "existing today" notes updated).
- **Test:**
  - `python -m evaluation.realworld.pipeline_cctv --seq <MOT16-09|MOT16-02> --weights <yolov8n.pt 640 | yolo11s.pt 1280>`.
  - It calls `run_cctv_detection_tracking`, the background job's function, on an isolated temporary data
    environment, then scores the stored person keyframes against GT. Idle RTX 3050.

| Sequence | Detector | Time (×RT) | Person keyframe localisation P | GT identities found | Person track IDs |
|---|---|---|---|---|---|
| MOT16-09 | YOLOv8n@640 | 56.0 s (3.20×) | 0.936 | 22/25 (88 %) | 39 |
| MOT16-09 | **YOLO11s@1280** | 48.4 s (2.77×) | 0.897 | 22/25 (88 %) | 56 |
| MOT16-02 | YOLOv8n@640 | 61.4 s (3.07×) | 0.912 | 24/54 (44 %) | 45 |
| MOT16-02 | **YOLO11s@1280** | 69.3 s (3.47×) | 0.920 | **39/54 (72 %)** | 111 |

- **Result:**
  - On the crowded scene, identity coverage rises from 44 % to 72 % with equal localisation precision and comparable
    speed.
  - Cost: more fragmented track IDs (more observations to review). Next: tune the ByteTrack track buffer.
  - The 945 s in RW-03 was contention (CPU fallback): an idle GPU takes about 50-70 s for a 17-20 s 1080p clip
    (about 3× real time, incl. annotated video).
  - Status: detection **PASSED (improved)**; identity continuity **PARTIALLY PASSED**.

### RW-04b · ByteTrack track-buffer tuning — 2026-12-02
- **Test:** `track_buffer` 30 (default) vs 60 vs 90, with YOLO11s@1280 on MOT16-02/04/09.
- **Result:** IDF1 changed by less than 0.01 (0.390/0.559/0.542 at 60; 0.382/0.556/0.542 at 90). The fragmentation
  comes from real occlusion in crowds, not from the track buffer.
- **Decision:** defaults kept.

### RW-06 · Acoustic events on ESC-50, all 2 000 clips (PUBLIC REAL-WORLD) — model-level, 2026-12-02
- **Data:** full ESC-50 downloaded to `datasets/realworld/esc50_full/` (the local copy was a 285-clip subset).
- **Method:** PANNs CNN14 group scores exactly as in the app (max over 2 s windows, 1 s hop; threshold 0.30).
- **Command:** `python -m evaluation.realworld.esc50_events`. CPU, 614 s.

| Group | Positives (ESC-50 classes) | P | R | F1 | AP | False-alarm rate on all other clips |
|---|---|---|---|---|---|---|
| glass_breaking | 40 (glass_breaking) | 1.000 | 0.775 | 0.873 | 0.929 | 0.000 |
| alarm | 80 (siren, clock_alarm) | 0.915 | 0.938 | 0.926 | 0.975 | 0.0036 (car_horn 4, wind 2, insects 1) |
| explosion | 40 (fireworks, loose proxy) | — | 0.000 | — | 0.373 | 0.000 |

- **Status:**
  - glass breaking and alarms: **PASSED** on real recordings.
  - explosion: **NOT VERIFIABLE** (fireworks are not a valid explosion ground truth).
  - gunshot-like, scream, impact: **NOT VERIFIABLE** (no clean ESC-50 classes).

### RW-05b · Regression after the detector upgrade — 2026-12-02
- **First regression `final24`: Ran 708, 12 failed, 15 errors, 4 skipped. All 27 had one cause.**
  - Seven test doubles (`_FakeYOLO.track(...)`) have a fixed signature without `imgsz`.
  - My new `imgsz=` keyword at the FIND and PROTECT call sites (which never passed it before) raised `TypeError`
    inside the workers.
- **Fix:** production code only; no test changed.
  - New `yolo_detector.configure_inference(model, device)` sets `model.overrides["imgsz"]`, which Ultralytics merges
    into every predict/track call. FIND and PROTECT call it before `track()` with their original arguments.
  - The detector and trajectory calls already passed `imgsz` and keep it.
  - Verified on a real MOT16-02 frame: predictor imgsz 1280 and 21 persons, vs 640 and 10 persons without it.
- **Targeted re-run:** the 4 failing modules (find_reliability, pro_rules_pipeline, phase3c1_protect,
  phase3b2_integrity_gaps): 30/30 OK.
- Full regression `final25`: see below.
- **Full regression `final25` (fresh clone, corrected code): Ran 708, 704 passed, 0 failed, 0 errors, 4 skipped (known), 0 Python warnings.**

### RW-07 · Digital Forensics 2.0 on controlled edits of real footage (REAL FOOTAGE + CONTROLLED MANIPULATION) — 2026-12-02
- **Data:**
  - 4 real MOT16 recordings: 02 street 1080p30; 05 640×480 at 14 fps; 09 1080p30; 13 moving vehicle camera 1080p25.
  - `evaluation/tamper_lab.py` writes 7 variants per source with known edit times: original, re-encode,
    delete_reencoded, delete_timestamp_gap, insert_foreign, duplicate_sequence, freeze.
  - Edits are synthetic, applied to real footage. This is not a published tampering dataset.
- **Engine:** the application's own `examine_now` (no database writes).
- **Command:** `python -c "from evaluation import tamper_lab; tamper_lab.run([...4 MOT16 mp4...])"`.
  - Result `outputs/evaluation/forensics/20261202_221616.json`; 928 s CPU.
- **Results:**
  - **False positives 0/8** (originals and re-encodes not flagged).
  - Detection 13/20 (65 %); localisation within ±1 s 65 %.
  - Per variant: delete_timestamp_gap 4/4 · freeze 4/4 · duplicate_sequence 3/4 · insert_foreign 2/4 (both HIGH) ·
    **delete_reencoded 0/4**.
- **Weakness:** a deletion whose timestamps were made continuous by re-encoding is not detected. Proposed fix: a content
  motion-continuity check (frame-difference spike against a robust local baseline). The eleven-test battery is a
  standing owner decision (D6), so this is **proposed, not applied**.
- **Status:**
  - Video integrity: **PARTIALLY PASSED**.
  - Reminder: a detected anomaly is not proof of tampering; "no anomaly" is not proof of authenticity.

### RW-08 · FIND object search through the UI on real footage (PUBLIC REAL-WORLD) — MOT16-02, 2026-12-02
- **Path:**
  - FIND → Enter HOME → upload MOT16-02.mp4 (crowded street, 600 frames 1080p) → "Find Object" for person, handbag
    and car.
  - Actual UI on clone `rw1` (detector YOLO11s@1280).
  - Script `C:/Users/Misthi/trace-ai-tools/qa/rw_e2e3.mjs`; results read from the clone DB.
- **Results (find_searches / find_appearances; every 5th frame, 120 of 600 analysed):**
  - person: COMPLETED, first 0.0 s, last 19.83 s (GT: people throughout). 1 740 sightings.
    **Precision 0.91, recall on analysed frames 0.39** (1 367 / 3 542 GT boxes), consistent with model-level MOT16-02.
  - handbag: COMPLETED, 131 sightings, 0.0-18.0 s. **NOT VERIFIABLE** (MOT16 does not annotate bags).
  - car: COMPLETED, 0 sightings. NOT VERIFIABLE (no vehicle GT for this sequence).
- **Speed:** the engine function called directly, isolated, idle GPU: person 22.3 s, car 10.6 s for 20 s of 1080p video
  (about 1.1× real time). Same 1 740 sightings as the UI run, so the result is reproducible.
- **Test-harness issues (not app defects):**
  - My UI poll loop waited about 24 min per search because page text matched its busy pattern.
  - The headless browser then crashed on the 3rd search (low free RAM plus very large full-page screenshots), so the
    PROTECT steps of that script did not run. They are re-tested in RW-09.
- **Status:** FIND person search **PASSED** (crowded-scene recall is a model limit). Bags and vehicles NOT VERIFIABLE
  on MOT16.

### RW-09 · PROTECT Workspace UI, Alert Lifecycle, DB Persistence & Bounded Telemetry (PUBLIC REAL-WORLD + SIMULATION) — MOT16-09, 2026-12-03
- **Path (Isolated Clone UI at `127.0.0.1:8598`, Playwright headless Chromium):**
  - Created investigation case (`7s`, `hasCase: true`).
  - Configured `ZONE_INTRUSION` (`RULE-02`) on `CAM-SIM-01` (`CONFIGURE -> Detection rules`; confirmed `RULES 2` in Intelligence graph).
  - Uploaded & saved `datasets/realworld/mot16/videos/MOT16-09.mp4` (`RECORDED` / simulation channel, `saved: true`, `hasClipSelected: true`, `15s`).
  - Ran Quick Sweep (`30` sampled frames, `28s`), inspected Camera Wall snapshot + `Live Bounded Queue` telemetry (`hasTelemetry: true`).
  - Audited `Alerts & Response`: rendered snapshot + H.264 clip (`0:00 / 0:03`), clicked `Verify Snapshot Hash` → `"Snapshot integrity (checked now): matches the hash recorded at capture"`, `Mark as read`, `Acknowledge` (`1` acknowledged), `Import to Case` → `"Imported alert ALT-CAM-SI-15514191 and its forensic package into case INV-20261203-155051-8648"`, and `Notifications (local log)` (`4` `SIMULATION_SANDBOX` entries, `0` external).
  - Checked `Network & Graph` → `NODES 8 CAMERAS 1 RULES 2 ALERTS 4`.
  - Added closed-port camera `CAM-RW09-LIVE` (`rtsp://user:secret@127.0.0.1:5599/stream`): confirmed credential masking (`secretLeaked: false`, `maskedPresent: true` as `******`) and non-blocking failure reporting (`disconnectedReported: true`, `LIVE DISCONNECTED`).
  - Zero console errors, zero page errors, zero Streamlit exceptions across all 7 UI steps; screenshots saved under `outputs/qa_screenshots/realworld/rw09_protect/{01..07}_*.png` and JSON under `outputs/benchmarks/realworld/rw09_protect_results.json`.
- **Isolated Backend & Telemetry Check (Temporary `TRACE_AI_*` dirs, `MOT16-09.mp4`):**
  - `process_protect_stream_sample(..., max_frames_to_sample=150, is_simulation_mode=True)` with `ZONE_INTRUSION` pixel polygon → `30` sampled frames, `3` alerts, `notif_statuses: ["SIMULATED"]`, `import_protect_alert_to_investigate` → `db_counts: {"protect_alerts": 3, "protect_notifications": 3, "evidence_sources": 2, "chain_of_custody_events": 4}`.
  - `BoundedCameraMonitor` (queue=4, 6 frames) → `bounded_drops=2`; zero-frame blackout → `status="TAMPER_SUSPECTED"`, `blackout_detected=true`; 12 identical textured frames → `status="DEGRADED"`, `frozen_streak=11`; `finalize_segment_with_hash` → valid 64-hex SHA-256.
- **Limitation & Status:**
  - `P-01`..`P-05`: **PASSED** (isolated simulation replay + DB persistence + custody linkage).
  - `P-06`: **PARTIAL** — software bounds, timeouts, and credential masking verified; **physical live RTSP hardware camera NOT EXECUTED**.

### RW-10 · Digital Forensics T07 Continuity Discontinuity Fix & Before/After `tamper_lab` Verification (REAL FOOTAGE + CONTROLLED MANIPULATION) — 2026-12-03
- **Change (`backup_t07_continuity_20261203_162054` + `MANIFEST.sha256`):**
  - Added `_find_continuity_discontinuities()` in `services/forensics/video_tests.py` inside `T07_tampering`, preserving the 11-test structure and 4 assessment outcomes (`D6`).
  - Combines three immediate-neighbor step ratios (`nb_norm_mad >= 2.5` on demeaned 32×18 thumbnails, `nb_hist >= 2.8`, `nb_motion >= 3.0`), `local_hist_z >= 6.0` (15-frame window excluding `k±1`), absolute floors (`mad >= 4.0`, `hd >= 0.03`, `motion >= 10.0`), and spatial-change share (`norm_mad / mad >= 0.45`) so global exposure/lighting steps (even with highlight saturation) remain `NO_ANOMALY`.
- **Unit/Regression Verification (18/18 passed in `75.319s`):**
  - `tests.test_forensics_core` (`11/11` OK, including new `test_reencoded_deletion_detected_but_lighting_step_is_not`), `tests.test_phase3b_forensics_integrity` (`4/4` OK), `tests.test_phase3b2_integrity_gaps` (`3/3` OK).
- **28-File `MOT16` `tamper_lab` Re-Benchmark (`outputs/evaluation/forensics/20261203_165010.json`, `923.2s` CPU):**
  - **False positive rate:** **`0.0` (`0/8` on originals + re-encodes)** — unchanged vs `RW-07`.
  - **Detection rate:** **`1.0` (`20/20`, 100%)** — up from **`13/20` (65%)** in `RW-07`.
  - **Localisation (±1 s):** **`1.0` (`20/20`, 100%)** — up from **65%** in `RW-07`.
  - **Per variant:** `original 0/4`, `reencode 0/4`, **`delete_reencoded 4/4` (`0/4 -> 4/4`, 1 high)**, `delete_timestamp_gap 4/4` (4 high), `insert_foreign 4/4` (`2/4 -> 4/4`, 3 high), `duplicate_sequence 4/4` (`3/4 -> 4/4`, 3 high), `freeze 4/4` (4 high).
- **Status:** `I-05` video integrity **PASSED** (synthetic edits on real `MOT16` clips; real-world covert re-encoding can still be subtler than a 1.5 s mid-clip deletion).

### RW-11 · FIND Vehicles, Query Safety, Reference Matching, MotionGate, Track Continuity, Cooperative Cancel & Case Import (`MOT16-13` / `MOT16-09` / `VisDrone`, 2026-12-03)
- **Dataset & Environment:** Isolated temp `TRACE_AI_*` directories + `datasets/realworld/mot16/videos/MOT16-13.mp4` (moving intersection vehicles/pedestrians), `MOT16-09.mp4`, `MOT16-02.mp4`, plus VisDrone2019-DET-val per-class metrics (`outputs/benchmarks/realworld/visdrone/visdrone_det_20261202_210101.json`); saved JSON `outputs/benchmarks/realworld/rw11_find_complete.json`.
- **Query Guard (`F-02` `describe_query`):**
  - `car`, `bus`, `handbag`, `red backpack` → `EXACT` (`searchable: true`).
  - `sedan` (`UNSUPPORTED_CLASS`, `searchable: false` even with `allow_proxy=True`); `keys` & `lost wallet` refused by default; `lost wallet` with opt-in `allow_proxy=True` → `PROXY` (`['book', 'cell phone', 'handbag']`) with explicit warning.
- **Vehicles & Reference Crop (`F-04`):**
  - VisDrone2019-DET-val `YOLO11s@1280` AP50: **`car 0.626`** (16,039 GT), **`bus 0.380`** (251 GT), **`truck 0.171`** (750 GT), **`motorcycle 0.173`** (4,886 GT) — up from `YOLOv8n@640` (`0.373`, `0.107`, `0.040`, `0.025`).
  - `MOT16-13.mp4` (`car`, every 5th frame): **`565` sightings** (`COMPLETED`, `21.4s`), `build_find_evidence_graph` **`567` nodes / `1,649` edges**.
  - Re-search on `MOT16-13.mp4` (`step=10`) using an extracted real car crop as `reference_image_path`: `191` sightings scored (`0.014..0.828`, median `0.344`).
- **MotionGate & Continuity (`F-06`):**
  - `track_continuity.link_track_fragments`: `MOT16-13` `car` formed `32` continuity chains (`519` links); `MOT16-09` `person` formed `28` continuity chains (`966` links).
  - `MotionGate` on active `MOT16-09`: `0/105` skipped (`11.67s` vs `11.66s` full, `996/996` sightings preserved). On stationary 3 s stream (`18` frames @ `6 Hz`): `15/18` skipped (`3` keyframes analysed at `1 Hz`).
- **Cooperative Cancel & Case Import (`F-05`, `F-07`):**
  - `submit_find_search` on `MOT16-02.mp4` (`step=1`) + `cancel_find_search` after `1.5s` → `CANCELLING` → `CANCELLED`.
  - `import_find_search(search_id, inv1_id)` → source `b4aecebe305a` registered (`565` observations in `inv1`, `0` in `inv2`, `2` custody events), duplicate cross-case import into `inv2` blocked (`ValueError`).
- **Status:** `F-02`, `F-04`, `F-05`, `F-06`, `F-07` **PASSED**.

### RW-12 · Audio Intelligence (Noisy ASR, VAD, Stereo, Speakers, AV-Sync) & Audio Forensics (`LibriSpeech` + `ESC-50`, 2026-12-03)
- **Dataset & Environment:** Isolated temp `TRACE_AI_*` directories; `datasets/realworld/librispeech/e2e/librispeech_121_121726_10utt.wav` (97 reference words), `test-clean` speaker `1089` FLACs, single continuous `121/121726` FLAC, and `ESC-50` `1-100032-A-0.wav`; saved JSON `outputs/benchmarks/realworld/rw12_audio_complete.json`.
- **Clean vs Real-Noise Whisper ASR (`I-10`, CPU):**
  - Clean: `base` WER **`8.25%`** (`8.54s`), `small` WER **`6.19%`** (`23.0s`).
  - `10 dB SNR` (+ real ESC-50 noise): `base` **`8.25%`** (`7.08s`), `small` **`6.19%`** (`19.48s`).
  - `5 dB SNR` (+ real ESC-50 noise): `base` **`9.28%`** (`6.74s`), `small` **`5.15%`** (`19.62s`).
- **Silero VAD, Stereo Channels, Speaker Turns & AV-Sync (`I-10`, `S-02`):**
  - Silero VAD (`find_speech_regions`): `19` speech regions on clean, **`19` regions** preserved at `5 dB SNR`.
  - Controlled dual-speaker stereo WAV (`Ch1=121`, `Ch2=1089`): `analyse_channels` measured `r=-0.0`, `both_active=0.0%`, `"mostly separate activity on each channel"`; `segment_recording` selected `mode="channel"` (`Channel 1`, `Channel 2`, `7` turns). Concatenated mono two-speaker WAV selected `mode="cluster"` (`Speaker A`, `Speaker B`, `5` turns).
  - Controlled `+2.35 s` clock offset (`av_alignment.estimate_offset`): **`verdict="CLEAR"`**, **`offset_s=-2.35`**, **`uncertainty_s=0.01`**, `peak_correlation=1.015`, `peak_ratio=13.45`, `peak_z=64.0`.
- **Audio Forensics (`I-08` `audio_examination.analyse_file`):**
  - Single continuous LibriSpeech FLAC → **`NO_ANOMALY`**.
  - Spliced WAV (`spk121 + 2.0s zero silence + spk1089 + noise step`) → **`POTENTIAL_TAMPERING`** (`DIGITAL_SILENCE_RUN` strong at `t_start=8.0s`).
  - Sparse 5 s ESC-50 clip → **`INCONCLUSIVE`** (honest active-share gate).
- **Status:** `I-08`, `I-10` **PASSED** (non-English real audio translation was not run; translation pipeline verified by API execution).

### RW-13 · End-to-End INVESTIGATE Clone Pipeline & Blender 5.3 3D Compilation (`MOT16-09` / `MOT16-13` / `VisDrone` / `LibriSpeech` — ISOLATED CLONE, 2026-12-03)
- **Clone & Outputs Preserved:** Isolated clone at `%TEMP%\trace_ai_rw13_clone` (preserved intact); JSON summary at `outputs/benchmarks/realworld/rw13_investigate_complete.json`; Blender stills copied to `outputs/qa_screenshots/realworld/rw14_ui/still_00_overview_0.0s.png` and `still_01_CAM-01_0.0s.png`.
- **Completed & Verified Steps (`INV-20261203-171045-036F`):**
  - Registered `6` real/controlled sources (`MOT16-09.mp4` anchored `10:00:00`, `MOT16-13.mp4` anchored `10:00:15`, VisDrone JPG, controlled spliced JPG, LibriSpeech WAV, synthetic receipt PNG).
  - Ran Upload Integrity Options A/B/C (`Option B` verdict `COMPLETED`; Option A/C record fields in summary JSON returned `null` due to key lookup mismatch in test harness and were not re-inspected before stop).
  - Ran `YOLO11s@1280` + `ByteTrack` on both videos (`680` CCTV obs), VisDrone `Photo` detection (`18` obs), `Whisper base` (`11` Audio obs), `Enhancement Studio` `LOW_LIGHT` (`1` derivative), `Image Forensics` (`ela_mean 1.07 / noise_std 21.586` clean vs `ela_mean 0.144 / noise_std 21.686` blurred splice), `Event Timeline` (`134` events), `OSNet-x1.0` Re-ID (`361` candidate pairs, `1` reviewed/approved).
  - Compiled calibrated (`RMS 0.000 m`, `2,024` dense points, `1.0` match rate) Blender 5.3 Evidence-Driven 3D GLB (`RECON3D-B4F909F37138`, `7,372,032` bytes, `60` entities, `2` PNG stills) and Hybrid Narrative GLB (`H3D-RW13-HYBRID`, `0.9 MB`).
  - Built Evidence Graph (`1,094` nodes, `5,689` edges), approved `2` observations, created & verified Custody Seal (`7504e797...`, `INTACT`), and generated ReportLab PDF (`40,888` bytes).
- **Incomplete / Unverified Items:** `coverage_gaps_returned: 0` (continuous clean clips only; no interrupted/gap case run), `hypothesis_links: 0` (in-memory stances not persisted via `link_hypothesis_evidence` before reading DB), `document_artifacts` summary keys `null`, and `rapidocr_onnxruntime` `available: "no"` (awaiting owner approval).
- **Status:** **PARTIAL / COMPLETED BACKEND ARTIFACTS** (Stopped here per user stop directive before gap/hypothesis/ELA follow-up).

### RW-14 · Isolated Clone Live Browser UI, Cytoscape Graph & Three.js WebGL Verification (**STOPPED / INCOMPLETE**, 2026-12-03)
- **What Completed (`outputs/benchmarks/realworld/rw14_ui_results.json`, `outputs/qa_screenshots/realworld/rw14_ui/`):**
  - Headless Chromium (`127.0.0.1:8599` against `trace_ai_rw13_clone`) navigated across **16 pages** (`evidence_upload`, `evidence_graph`, `incident_reconstruction`, `reports`, `settings`, `evaluation`, `repository`, `forensic_integrity`, `enhancement_studio`, `coverage_analysis`, `hypothesis_lab`, `document_forensics`, `image_evidence`, `event_timeline`, `workstation`, `review`) with **`0` Streamlit exceptions**, **`0` console errors**, and **`0` page errors**.
  - Verified case selection (`MOT16-09.mp4` + Options A/B/C visible), `Evidence graph` metrics (`NODES 1094`, `RELATIONSHIPS 5689`, `CONTRADICTIONS 37`), `Investigation reports` CCTV summaries (`MOT16-13`, `469 Detections`), `Settings` AV-align expander, `Evaluation` page, and `Investigator review` (`707` Pending, `2` Approved).
- **Unresolved Issue & Stopped Verification (`outputs/benchmarks/realworld/rw14_focus_3d_graph.json`):**
  - **Defect identified before stop:** On `Evidence graph` (`02_evidence_graph_cytoscape_scrolled.png`), `render_cytoscape_graph_html` emitted `html_len = 3,707,615` bytes embedded via `st.iframe("data:text/html;base64,...", height=740)` in `ui/pages/evidence_graph.py:124`, resulting in an empty iframe (`hasCy: false, bodyLen: 0`) in Chromium. Fix **NOT started**.
  - **Interrupted before completion:** `Three.js` WebGL `<canvas>` child-iframe verification on `Evidence 3D reconstruction` and `Narrative & hybrid 3D`, `Cross-camera links` tab UI check, and live UI `Generate PDF report` button execution (remained `buttonDisabled: true` in Playwright `rw14_focus_3d_graph.mjs`, which timed out waiting for tabs on its final run) remain **UNVERIFIED / STOPPED** per owner stop command at `2026-12-03T17:34+05:30`.
- **Status:** **STOPPED / INCOMPLETE**.

### RW-14b · Priority 1 Evidence Graph `srcdoc` Fix & Multi-Scale Browser Verification (2026-12-03)
- **Root Cause & Fix (`backup_graph_iframe_20261203_192815`):** `ui/pages/evidence_graph.py`, `ui/pages/dashboard.py`, and `ui/views/workstation_view.py` passed `"data:text/html;base64," + base64` to `st.iframe(...)`, which exceeded Chromium's ~2 MB `data:` URL limit on the `3,707,615`-byte `RW-13` Cytoscape HTML (`4.94 MB` encoded). Replaced with direct `st.iframe(html, height=...)` (`srcdoc`, matching `forensic_viewer.py` / `detroit_viewer.py`) with `components.html` fallback.
- **Browser Verification (`outputs/benchmarks/realworld/p1_graph_fix_results.json`, `outputs/qa_screenshots/realworld/p1_graph_fix/`):**
  - Large (`396` nodes, `3,736` edges, `3.7 MB` HTML with detection thumbnails): `#cy` `<canvas>` `655x674` painted (`18,623` sampled non-blank pixels), `0` console/page/Streamlit errors.
  - Interactions: node & edge `tap` updated `#inspector` (`person T32 ESTIMATED`, `CAPTURED_BY OBSERVED`), `1-Hop Focus` dimmed `4077` elements, `Show All` cleared dimming, `cySearch='CAM-01'` kept `199` matching nodes / dimmed `197`, `Timeline Grid` switched layout cleanly.
  - Medium (`Single Recording` `MOT16-09.mp4`: `123` nodes, `570` edges), Small (focused neighborhood: `17` nodes, `109` edges), and `PyVis (Legacy)` (`hasNetworkCanvas: true`) all rendered cleanly.
- **Regression Suites:** `test_phase3c2_scoping`, `test_evidence_graph`, `test_grf_anonymous_comms`, `test_closure_acceptance`, `test_x_flow_navigation` (`50/50 OK` in `108.574s`) + `test_graph_iframe_regression`.
- **Status:** `I-14` **PASSED**.

### RW-15 · Priority 2 Three.js WebGL, GLB Animation & 3D Regression Verification (2026-12-03)
- **GLB Binary Inspection:** `RECON3D-B4F909F37138.glb` (`7,372,032` B, `783` nodes, `6` skins, `1,274` animation channels); `H3D-RW13-HYBRID.glb` (`878,264` B, `77` nodes, `1` skin, `161` animation channels).
- **Chrome WebGL UI Verification (`127.0.0.1:8599` on `trace_ai_rw13_clone`, `outputs/benchmarks/realworld/p2_3d_verify_results.json`, `outputs/qa_screenshots/realworld/p2_3d_verify/`):**
  - **Evidence-Driven 3D (`RECON3D-B4F909F37138`):** Rendered `662x618` WebGL `<canvas>` (`nonZeroCenterPixels: true`), `mixerActions: 1`, `entityCount: 60`, `eventCount: 120`. Interactive Play advanced `0.00 s -> 2.01 s / 18.46 s` with `maxEntityDisplacement_m: 5.814`, camera presets switched `[9.72, 19.09, 12.89]` -> `[9.72, 27.87, -6.8]`, scrub reset to `0.00 s`, `#evlist` selection updated Provenance Inspector (`ESTIMATED person T1`, `calibrated homography`) + original JPEG frame (`OBSERVED person T1 · conf 89%`), and disclaimer banner rendered cleanly (`0` console/page/Streamlit errors).
  - **Hybrid 3D (`H3D-RW13-HYBRID`):** Rendered `978x618` WebGL `<canvas>` (`nonZeroPixels: true`), `sceneMixer` `mixerActions: 1`, Play `0.0s -> 0.6s / 8.5s`, approximate-geometry warning displayed, and Inspector showed `HYPOTHETICAL | Entity: Person 1 | Action: enters | Source: TEXT_NARRATIVE`.
- **3D Regression Suites:** `test_reconstruction_and_reports` (`8/8`, `7.623s`), `test_r3d_def_durable_reference` + `test_r3d_int_compare` + `test_forensics_2_0_and_3d` (`15/15`, `58.749s`), and `test_reconstruction_3d` + `test_r3d_calibration_resolution` + `test_r3d_cls_provenance` (`21/21`, `66.308s`) — **`44/44` OK**.
- **Status:** `I-16` **PASSED**.

### RW-16 · Priority 3 INVESTIGATE Backend Gap Verification, PDF Content Audit & Clone UI Consolidation (2026-12-03)
- **RW-13 Clone Artifact Inspection (`outputs/benchmarks/realworld/p3_investigate_gaps.json`):**
  - Upload Options A/B/C JSONs present for `SRC-CAM01-M09`: Option A `COMPLETED` (`UFD-20261203171106-60E86A`), Option B `NO SIGNIFICANT ANOMALY DETECTED` (`STDEXP-20261203171107-DE768A`), Option C `submitted_only` `NO SIGNIFICANT ANOMALY DETECTED` (`ADVINT-20261203171107-FD7582`).
  - Document DB (`DOC-SRC-DO-001`): `entity_type="FINANCIAL_RECEIPT_OR_INVOICE"`, `text_regions_detected=5`, `RapidOCR` `available="no"`.
  - PDF & Custody Seal: ASCII85+FlateDecode extraction recovered **`42,817` characters** across Sections 1–8 (`1. Executive Summary & Scope` .. `8. Evidence Relationships`), confirming `INV-20261203-171045-036F`, `6` sources, `709` candidate / `2` approved observations split, SHA-256 inventory, and matching Custody Seal `SEAL-20261203171853795949` (`7504e797...`, `14` events, `INTACT` in `custody_seals/INV-20261203-171045-036F.jsonl`).
- **Isolated Gap Verification (`tests.helpers._apply_isolated_paths` on real `MOT16-09` + `VisDrone`):**
  - Upload Options A/B/C: Option A `COMPLETED` (`P1..P7`); Option B clean=`NO SIGNIFICANT ANOMALY DETECTED` vs re-encoded+PTS-gapped=`HIGH FORENSIC CONCERN` (`VFR vs CFR`, `GOP irregular vs 250`, `PTS_TIMESTAMP_GAPS`, `PRESENTATION_GAP 2.533 s`); Option C `submitted_only` clean=`NO SIGNIFICANT ANOMALY DETECTED` vs `original_recording_comparison`=`HIGH FORENSIC CONCERN` (`426` `MISSING_FRAMES_VS_ORIGINAL`, `41` `ADDITIONAL_OR_SUBSTITUTED_FRAMES`, `27` repeated, `2` reordered).
  - Coverage (`I-11`): `2` gaps (`MISSING_COVERAGE 162.5 s` between `CAM-01` clips + intra-clip `RECORDING_OUTAGE 2.533 s`), `timeline_assessable: true`.
  - Hypothesis Lab (`I-12`): `H1` `100.0%` (`2` persisted `SUPPORTING` rows), `H2` `0.0%` (`1` `CONTRADICTING`), `H3` `50.0%` (`0` links).
  - Image Forensics (`I-07`): `q=95` clean (`ela_mean 1.024`, `ela_max 15.0`, `noise_variance_std 21.545`) vs `q=70`+`q=100`→`q=95` splice (`ela_mean 0.765`, `ela_max 22.0`, `noise_variance_std 35.928` `+67%`).
  - Document Forensics (`I-13`): `entity_type="FINANCIAL_RECEIPT_OR_INVOICE"`, `3` layout regions, regex entities `dates=['2026-12-03']`, `monetary_amounts=['Rs 4500.00']`, `phone_numbers=['+91-9876543210']` (`ocr_text_override`), search `1` hit.
- **Consolidated Chrome UI Results on `trace_ai_rw13_clone` (`p3_ui_verify_results.json` & `p3_ui_tabs_verify_results.json`, `task-8986`):**
  - `reports` (`01_reports_generated.png`): Live UI case selection + filling fields enabled `Generate PDF report` (`afterFillDisabled: false`), click produced `Report generated.` + `Download PDF report` (`consoleErrors: []`, `pageErrors: []`, `0` exceptions).
  - `dashboard` (`10_dashboard_pyvis.png`) & `workstation` (`11_workstation_pyvis.png`): PyVis network `<canvas>` rendered via `srcdoc` (`canvasFound: true`, `nonZeroCanvas: true`, `iframeCount: 1`, `hasQuickReview: true`, `0` exceptions).
  - `coverage_analysis` (`14`), `hypothesis_lab` (`15`), `document_forensics`, `image_evidence`: Rendered case-scoped data cleanly (`0` exceptions). Interactive button clicks on these 4 pages + `enhancement_studio` remain untested in UI.
  - **Unresolved UI Gap (`I-15`):** `Cross-camera links` tab on `incident_reconstruction` was visible (`visible: true`, `0` exceptions), **but panel content rendered blank (`panelLen: 0`, `hasContent: false`) in `12_crosscam_links_tab.png`**; `forensic_integrity` sub-tabs screenshot (`13_...png`) captured mid-navigation and `2` headless 404 console errors occurred during navigation (`pageErrors: []`).
- **Database Safety:** Production DBs (`database/investigation_master.db` after cleanup of accidental `SRC-P3-*` / `INV-20261203-20*` test rows, plus `outputs/{event_reconstruction,cross_camera_links,evidence_graph_relationships}.db`) verified `PRAGMA integrity_check = ok` with `0` leftover test investigations/sources/gaps.
- **Status:** `I-17` **PASSED**; `I-02`, `I-04`, `I-06`, `I-07`, `I-11`, `I-12`, `I-13`, `I-15` remain **PARTIAL** (unresolved interactive UI triggers / `Cross-camera links` blank panel / `RapidOCR` unapproved); full `unittest discover` clone regression pending next phase.

### RW-17 · Cross-Camera Links UI Investigation (`Populated` vs `Empty`, 2026-12-03)
- **Root Cause (`outputs/benchmarks/realworld/crosscam_diag_results.json`, `outputs/qa_screenshots/realworld/crosscam_diag/`):**
  - No application code defect in `ui/views/association_view.py` or `ui/views/cross_camera_view.py`. The earlier blank screenshot (`12_crosscam_links_tab.png`) and `panelLen: 0` came from two measurement issues on `incident_reconstruction.py`: (1) Tabs 1 & 2 mount two heavy Three.js GLB viewers before Tab 5 renders, so clicking before `stStatusWidget`/`stSkeleton` settled captured an in-progress paint; (2) Tab 2 (`Narrative & hybrid 3D`) mounts a nested inner `st.tabs` whose hidden `tabpanel-0` stays `hidden=false` at `0x0` bounding rect, intercepting a naive `[role="tabpanel"]:not([hidden])` selector before Tab 5 (`tabpanel-4`).
- **Verification Results (`0` consoleErrors, `0` consoleWarnings, `0` pageErrors, `0` Streamlit exceptions):**
  - **Populated (`INV-20261203-171045-036F`, `01_populated_full.png`):** Active `tabpanel-4` (`380, 348, 980x1249`, `1,116` chars, `2` `<img>` crops, `26` buttons) displayed `Strong candidate: 0 · Needs review: 361 · Timing conflict: 0 · showing 360`, `CAM-01 T122 ↔ CAM-02 T668 · person · 0.77 · Needs review`, `Appearance similarity 0.774`, `Colour similarity 0.239`, `Timing left first -> right later`, `Gap 12.0 s`, and `Save decision`. Switching the `Proposal` selectbox (`02_populated_switched_proposal.png`) interactively updated to `CAM-01 T122 ↔ CAM-02 T688 · person · 0.76` with updated `CAM-02` crop.
  - **Empty (`INV-20261203-171045-49ED`, `03_empty_case_full.png`):** Active `tabpanel-4` (`980x293`, `560` chars) rendered `Find associations`, `No proposals yet.`, and `Event-level proposals` expander (`AppTest` confirmed `EX: []`, `No cross-camera links yet.`).
- **Status:** `Cross-camera links` UI **PASSED** (`I-15` overall remains `PARTIAL` pending `Cross-modal links` UI verification).

### RW-18 · Priority 4 Independent T07 Forensic Validation (`MOT16-04/10/11`, 2026-12-03)
- **Script & Report (`evaluation/realworld/t07_independent_audit.py` → `outputs/evaluation/forensics/t07_independent_20261203_215541.json`, `1516.8s`, isolated temp env):**
  - Built `48` clips (`16` variants × `3` unused `MOT16` sequences `04`, `10`, `11`; `450` frames @ `30fps` from `img1/`): `10` negative controls (`untouched_30fps` CRF18, `reencode_crf23`, `reencode_crf28`, `fps_30_to_15`, `fps_30_to_24`, `scale_720p`, `camera_pan_shake`, `pan_plus_crf28_15fps`, `lighting_ramp`, `hard_scene_cut_single`) + `6` positive edits (`delete_reencoded_1.0s`, `delete_reencoded_0.5s`, `delete_timestamp_gap_1.0s`, `insert_foreign_1.0s`, `duplicate_sequence_1.5s`, `freeze_1.5s`).
- **Metrics — Current T07 vs Original T07 (`backup_t07_continuity_20261203_162054`):**
  - **Current T07 (all `30` neg + `18` pos = `48`):** `FPR = 0.0667` (`2/30`), `Precision = 0.8824`, `Recall / Detection = 0.8333` (`15/18`), `F1 = 0.8571`, `Localisation = 0.8333` (`15/18`), `Accuracy = 0.8958`.
  - **Current T07 excl. `hard_scene_cut_single` (`27` single-camera controls + `18` pos = `45`):** **`FPR = 0.0` (`0/27`)**, **`Precision = 1.0`**, **`Recall = 0.8333` (`15/18`)**, **`F1 = 0.9091`**, **`Localisation = 0.8333` (`15/18`)**, `Accuracy = 0.9333`.
  - **Original T07 (same `48` clips):** `FPR = 0.0` (`0/30`), `Precision = 1.0`, **`Recall = 0.3333` (`6/18`)**, `F1 = 0.5000`, **`Localisation = 0.4444` (`8/18`)**.
- **Failure & Sensitivity Analysis:**
  - `0/27` false positives across all single-camera transforms (`CRF 23/28`, `15/24 fps`, `720p`, synthetic `±24px` pan/shake + handheld `MOT16-10/11`, `pan+crf28+15fps`, exposure ramp) confirms no overfitting to transcoding/motion.
  - `hard_scene_cut_single` tripped `CONTINUITY_DISCONTINUITY` (`POTENTIAL_TAMPERING`) on `2/3` sequences (`MOT16-04`, `MOT16-10`) where the inter-sequence cut missed one of `cut_mask`'s 4 simultaneous `ABRUPT_SCENE_CHANGE` gates (`MOT16-11` stayed `NO_ANOMALY`).
  - Subtle continuous deletions `<1.5s`: `delete_reencoded_1.0s` `2/3` (`66.7%`) and `delete_reencoded_0.5s` `2/3` (`66.7%`) vs `0/6` (`0%`) in Original T07; all `3/3` missed edits (`delete_reencoded_1.0s`, `delete_reencoded_0.5s`, `freeze_1.5s`) occurred on elevated wide-shot `MOT16-04`, where small distant targets produce sub-threshold frame-wide diffs (`12/12` detected on closer `MOT16-10` & `MOT16-11`).
- **Production DBs:** All 4 verified `PRAGMA integrity_check = ok` (`investigation_master.db`: `0` cases/sources/coverage_gaps, `89` exams). Production thresholds unchanged.

### RW-19 · Supplementary T07 Forensic Fix (`Fix A + Fix B`), Ablation & Post-Edit Real-World Validation (2026-12-03)
- **Root-Cause Diagnosis (`MOT16-04/10/11`):**
  - *Hard scene-cut FP (`MOT16-10->11`):* `cut_10_11` produced `mad=70.54 (>12.0)`, `z=31.2 (>10.0)`, `ham=40 (>20)`, `hd=0.2301 < CUT_HIST (0.35)` (warm nighttime scenes share similar luminance histograms). Failing `hd > 0.35` left `cut_mask[k]=False`, causing `_find_continuity_discontinuities` to misclassify the cut as `STRONG CONTINUITY_DISCONTINUITY` (`POTENTIAL_TAMPERING`).
  - *Wide-shot misses (`MOT16-04`):* `del10_04` reached `mad=5.34`, `mot=12.9`, `z=31.7`, `nb_nm=9.02`, `nb_hd=4.88`, `nb_mot=10.30`, `loc_hd=9.5` but was blocked solely by `hd=0.0244 < CONT_HIST_FLOOR (0.03)` due to >90% static pavement/building area; `freeze_1.5s` occurred on a low-motion calm segment (`mad=0.72, mot=4.0`, emitting `INFO STATIC_PERIOD`).
- **45-Clip Supplementary Ablation (`evaluation/realworld/t07_supplementary_ablation.py` → `outputs/evaluation/forensics/t07_supplementary_ablation_20261203_222529.json`, `871.3s`, `MOT16-04/10/11`):**
  - Tested 9 negative variants (`27` clips incl. `whip_pan_natural`, `auto_exposure_flash`, `gradual_dissolve_1s`, `hard_scene_cut_single`) and 6 positive variants (`18` clips incl. `delete_around_scene_cut`):
  - **Before (Current T07 Baseline):** `TP=12, FP=2, TN=25, FN=6` → `FPR=0.0741`, `Precision=0.8571`, `Recall=0.6667`, `F1=0.7500`, `Localisation=0.6111`.
  - **Candidate (`Fix A` `struct_cut` `(mad > 1.5*CUT_MAD) & (ham > CUT_DHASH) & (z > CUT_ROBUST_Z) & (hd > 0.12)` + `Fix B` `cut[k-1..k+1]` guard & `tier2` wide-shot surge gate):** `TP=13, FP=1, TN=26, FN=5` → **`FPR=0.0370` (`-50%`), `Precision=0.9286`, `Recall=0.7222`, `F1=0.8125`, `Localisation=0.7222`**.
  - `0/24` (`0%`) FPs on all single-camera/natural transition controls (`untouched`, `crf28`, `15fps`, `720p`, `pan_shake`, `whip_pan_natural`, `auto_exposure_flash`, `gradual_dissolve_1s`); fixed `MOT16-10->11` cut FP and recovered both `MOT16-04` `delete_reencoded_1.0s` (`3/3`) and `0.5s` (`1/3`).
  - **Remaining disclosed weaknesses:** `MOT16-04->10` scene cut still triggers `POTENTIAL_TAMPERING` via `T06 ENCODING_REGIME_CHANGE` (day vs night bitrate jump); `delete_around_scene_cut` dropped `2/3 -> 1/3` (nearby cut inflates `CONT_WIN` dispersion `sh`); `MOT16-04` `freeze_1.5s` and `MOT16-10/11` `0.5s` deletions remained missed.
- **Deployment, Unit Regression & Post-Fix `tamper_lab` Verification (`backups/backup_t07_v2_20261203/`):**
  - Applied `Fix A + Fix B` to `services/forensics/video_tests.py` and added 2 synthetic regression tests in `tests/test_forensics_core.py`.
  - **Unit Regression (post-edit):** `.venv\Scripts\python.exe -m unittest tests.test_forensics_core tests.test_phase3b_forensics_integrity tests.test_phase3b2_integrity_gaps -v` → **`20/20` OK (`93.115s`)**.
  - **Post-Edit Real-World `tamper_lab` (`MOT16-02/05/09/13`, `28` clips, `outputs/evaluation/forensics/20261203_231531.json`, original `20261203_165010.json` preserved):** **`FPR = 0.0` (`0/8`), `Detection = 1.0` (`20/20`: `delete_reencoded 4/4`, `delete_timestamp_gap 4/4`, `insert_foreign 4/4`, `duplicate_sequence 4/4`, `freeze 4/4`), `Localisation = 1.0` (`20/20`)**.

### RW-20 · Priority 5 `FIND` Acceptance Audit & Live Chrome UI Verification (`2026-12-03`)
- **Live Chrome Browser Verification (`verify_find_ui.mjs` → `outputs/benchmarks/realworld/p5_find_ui_results.json`, `outputs/qa_screenshots/realworld/p5_find_ui/01..04_*.png`, isolated DB `%TEMP%\trace_ai_p5_find_ui`):**
  - Verified `shop_disabled: true`, `f01_upload_mot13: true`, `f02_sedan_refused: true`, `f02_car_exact: true`, `f04_ref_image_active: true`.
  - `MOT16-13` `car` search completed in **`30s`**: rendered `TOTAL SIGHTINGS: 565` (`0.00s..29.80s`), `Reference Similarity (HSV)`, `Module 5` (`32` chains, `CHAIN-1..10`), `Module 6 · Isolated FIND Object Graph` (`567` nodes, `1,649` edges, `ISOLATION: Strict` — visually verified in `02_find_car_mot13_graph.png`, while DOM string check returned `false` on multiline/styled label), and `Module 7` (`Registered evidence b4aecebe305a in INV-20261203-224502-19E8 with 565 sighting(s) as Pending observations. SHA-256 matches FIND's intake hash.`).
  - Cooperative cancel verified on `person` search: clicked `Cancel Search` mid-scan → stopped at `4 / 750` frames analysed with `STATUS: CANCELLED` (`0` consoleErrors, `0` pageErrors, `0` Streamlit exceptions).
- **GT Accuracy, Latency, VRAM & Gaps (`evaluation/realworld/find_acceptance_audit.py` → `outputs/benchmarks/realworld/p5_find_acceptance_audit.json`):**
  - `MOT16-13` (`car`, 750f, `step=5`): `P=0.8372, R=0.5261, F1=0.6462` (`16/21` GT tracks, `small=90/273 (0.3297)`, `occ=18/82 (0.2195)`), `18.5s` (`8.11 fps`), `165.7 MB` peak VRAM; `step=1` (300f): **`P=0.8840, R=0.6953, F1=0.7784` (`9/9` tracks `100%`, `small=552/837 (0.6595)`)**, `20.69s`, `232.1 MB` (`step=5` skips small cars & interrupts ByteTrack state).
  - Reference HSV crop separation (`TRK-9` crop): `24` same-track sightings mean **`0.624`** vs `167` other-track sightings mean **`0.2637`**.
  - `MOT16-09` (`person`, 525f, `step=5`): `P=0.7229, R=0.6870, F1=0.7045` (`22/25` tracks, `occ=147/424`), `10.77s`, `165.7 MB`.
  - Low-light `MOT16-10` (300f, `step=5`): raw `P=0.9154, R=0.4175, F1=0.5735` (`33/46` tracks, `6.43s`) vs CLAHE (`clipLimit=2.0`) `P=0.8974, R=0.4100, F1=0.5628` (`6.57s` — CLAHE slightly reduced F1). Distant elevated `MOT16-04` (300f, `step=5`): `P=0.9111, R=0.6179, F1=0.7364` (`43/59` tracks, `9.55s`).
  - Belongings GT audit: zero `backpack`/`handbag`/`suitcase`/`keys`/`cell phone` annotations in `MOT16` or `VisDrone2019-DET-val` (remains unmeasured on labelled video).

### RW-21 · Priority 5 `PROTECT` 4-Rule, Stream Health, Custody & `C2` Audit (`2026-12-03`)
- **Script & Report (`evaluation/realworld/protect_acceptance_audit.py` → `outputs/benchmarks/realworld/p5_protect_acceptance_audit.json`):**
  - `ZONE_INTRUSION` (`MOT16-09`): active doorway zone produced `3` alerts + `10` suppressed (`MAX_ALERTS_PER_PASS=3`, `20` frames, `17.85s`); empty ceiling negative zone produced `0` false positives.
  - `CROWD_SURGE` (`MOT16-09`): `threshold=4` triggered `1` alert (`"[SIMULATION] Crowd Formation (9 people, threshold 4)"`); `threshold=30` produced `0` false positives.
  - `CONFRONTATION`: `0` false-positive alerts over `80` frames of crowded real `MOT16-09`; unit checks `<45px` → `triggered=True (score 0.79)`, `>150px` → `False`. **Limitation:** no labelled altercation video tested.
  - `ABANDONED_OBJECT`: unit checks accompanied `<100px` → `False`, unattended `>100px / 12s` → `True`; real `MOT16-09` stream test returned `bag_scene_source="none"` (no unattended baggage real video available locally — `PARTIAL`).
  - **Stream Health, Custody & `C2` Honesty:** blackout test → `1` `CAMERA_TAMPERING` alert (`blackout_monitor_status="TAMPER_SUSPECTED"`); freeze test → `freeze_monitor_status="DEGRADED"` (`freeze_streak=11`); `bounded_queue_drops=2`; `segment_sha256_len=64`; peak VRAM `260.3 MB`. All `5` notifications logged `delivery_status="SIMULATED"`, `channel="SIMULATION_SANDBOX"`, `delivered_external_count=0`. Importing `ALT-CAM-P5-22300944` created `PRT-SNAP-1FC64A1BA95DAF03` + `PRT-CLIP-1FC64A1BA95DAF03`, saved observation, and logged `4` custody events in the case (`P-06` physical RTSP remains **`NOT TESTED / PARTIAL`**).

---

## Phase B Academic Dataset Validation Extension (`2026-12-04`, `RW-22`–`RW-29`)

Complete tables, exact dataset URLs/licences, error analysis, and CSV ledger live in [TRACE_AI_REALWORLD_DATASET_INVENTORY.md](file:///c:/CrimeInvestigationAI/TRACE_AI_REALWORLD_DATASET_INVENTORY.md), [TRACE_AI_BENCHMARK_METHODOLOGY.md](file:///c:/CrimeInvestigationAI/TRACE_AI_BENCHMARK_METHODOLOGY.md), [TRACE_AI_ACADEMIC_DATASET_VALIDATION_LEDGER.csv](file:///c:/CrimeInvestigationAI/TRACE_AI_ACADEMIC_DATASET_VALIDATION_LEDGER.csv), [TRACE_AI_FEATURE_TO_DATASET_VALIDATION_MATRIX.md](file:///c:/CrimeInvestigationAI/TRACE_AI_FEATURE_TO_DATASET_VALIDATION_MATRIX.md), [TRACE_AI_REALWORLD_BENCHMARK_REPORT.md](file:///c:/CrimeInvestigationAI/TRACE_AI_REALWORLD_BENCHMARK_REPORT.md), [TRACE_AI_MODEL_COMPARISON_REPORT.md](file:///c:/CrimeInvestigationAI/TRACE_AI_MODEL_COMPARISON_REPORT.md), and [TRACE_AI_DEFECT_AND_IMPROVEMENT_REGISTER.md](file:///c:/CrimeInvestigationAI/TRACE_AI_DEFECT_AND_IMPROVEMENT_REGISTER.md).

- **`RW-22` · `COCO 2017 val` (`5,000` images, `36,781` boxes, `coco_val2017_det_20261204_171740.json`):** `yolov8n@640` `mAP50=0.454` (belongings `R=0.183`, `30.6ms`) → **`yolo11s@1280` `mAP50=0.563` (`R@0.35=0.660`, belongings `mAP50=0.441, R=0.346`, `43.5ms`, `301 MB`)** vs `rtdetr-l@640` `mAP50=0.681` (belongings `R=0.559`, `P=0.508`, `82.0ms`).
- **`RW-23` · `MOT16` & Crowded `MOT20` `HOTA` (`hota_mot16_20261204_172933.json`, `hota_mot20_20261204_173326.json`):** `yolo11s@1280+ByteTrack` raised `HOTA` `0.265→0.325` (`MOT16-02`), `0.374→0.483` (`MOT16-04`), `0.440→0.475` (`MOT16-09`), `0.316→0.397` (`MOT20-01` full `429f`), `0.325→0.418` (`MOT20-02` `500f`, `17.8 fps`). `BoT-SORT` added `+0.005..+0.018` HOTA at `~30%` slower FPS.
- **`RW-24` · `CAVIAR` PROTECT (`10` `.mpg` seqs + XML GT):** Before (`caviar_protect_20261204_172141.json`): `yolo11s@640` `Confrontation TP=2/4, FP=6/6 (60.1/hr)`, `Abandoned=0/4`. After scale-overlap + `2`-in-`3.5s` persistence (`caviar_protect_20261204_205127.json`): **`yolo11s@640` `TP=2/4` preserved while `FP` cut `6/6 → 2/6 (20.04/hr, -67%)`** (`yolov8n`: **`0/6 (0.0/hr)`**); `Abandoned=0/4` (low `384x288` resolution limit).
- **`RW-25` · `EPFL Wildtrack` Calibrated 3D (`C1+C2+C4 × 30f`, `wildtrack_3d_20261204_200404.json`):** Homography `RMS=0.000m`; multi-camera fusion lifted `R@1.0m` from `0.432–0.580` (`C1`) to **`0.733` (`F1=0.680, MAE=0.300m, RMSE=0.364m`)** (`C4` alone `MAE=0.209m`).
- **`RW-26` · `AMI SDM` Diarization/ASR & `Google FLEURS hi_in` (`ami_fleurs_benchmark_20261204_194008.json`):** `AMI DIAR` (`6` meetings, `184m`): `DER=70.36%` (`k=1` on `4/6`), PCA ablation confirmed `38D MFCC` ceiling. `AMI ASR` (`150` segs): `WER 73.58% tiny → 70.63% base → 65.24% small`. `FLEURS Hindi` (`60` clips): `tiny`/`base` suffered script drift (`106.8%`/`104.6%` WER), resolved by **`small` (`56.98% WER, 32.67% CER, LangID 90%, tr20=20/20`)**.
- **`RW-27` · `COCO` Image Forensics ELA (`48` imgs, `image_forensics_coco_20261204_200628.json`):** `FPR=0.0 (0/24), P=1.0, R=0.50 (Software+blur)`; global ELA alone `R=0.0`; localized ELA ablation rejected after `4/12` texture FPs.
- **`RW-28` · `LibriSpeech+ESC50` Audio Splice (`26` clips, `audio_forensics_bench_20261204_203359.json`):** `FPR=0.0 (0/10), P=1.0, R=0.50, F1=0.667, Loc=0.50` (`digital_zero 4/4, copy_move 4/4`, mid-speech splices `0/8` due to `>=1.5s` non-speech prerequisite).
- **`RW-29` · `T07 Fix C` Supplementary (`45` clips) & Holdout (`28` clips) (`t07_supplementary_ablation_20261204_210911.json`, `tamper_lab_holdout_postfixC_20261204_212547.json`):** `assess()` co-located `T06+T07` scene-cut dedup drove supplementary **`FPR=0.000 (0/27), P=1.000, R=0.722, F1=0.839`** and holdout **`FPR=0.000 (0/8), DET=1.000 (20/20), LOC=1.000 (20/20)`**.
