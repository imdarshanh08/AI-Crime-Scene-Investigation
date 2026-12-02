# TRACE-AI — Project Manual & Architecture Defense Guide

> **Updated 2026-12-02:** Aligned with the current 24-page platform (`app.py`, SQLite schema v19, Gatekeeper lifecycle, Digital Forensics 2.0, Evidence Graph Cytoscape.js, Blender 5.3 / Three.js r128 3D reconstruction, FIND HOME, PROTECT local simulation/RTSP client, and static Future Vision — SENTINEL roadmap). See [README.md](README.md) and [TRACE_AI_DEVELOPMENT_LEDGER.md](TRACE_AI_DEVELOPMENT_LEDGER.md) for authoritative status records.

---

## 1. Quick Start (Windows 11)

Open PowerShell in `<project-root>` and run:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open **`http://localhost:8501`** in Chrome/Edge (with cookies enabled for Streamlit XSRF protection).

---

## 2. System Architecture & Hardware Configuration

- **Verified Host Machine:** AMD Ryzen 7, 16 GB RAM, Windows 11, Python `3.11.9`
- **GPU Acceleration:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA 12.6, `torch 2.11.0+cu126`), governed by `services/gpu_coordinator.py` (`TRACE_AI_GPU_BATCH_SLOTS=1`, `400 MB` free-VRAM guard with CPU fallback)
- **Computer Vision Pipeline:** YOLOv8 Nano (`yolov8n.pt`, `ultralytics 8.4.203`) with fresh-per-video ByteTrack tracking (`BoT-SORT` / `OC-SORT` optional), plus PyAV (`av 18.1.0`) H.264 (`yuv420p`) transcoding
- **Cross-Camera Re-ID (INVESTIGATE only):** `OSNet-x1.0` (`models/osnet_x1_0_msmt17.pth`) for anonymous appearance similarity leads; never biometric identity
- **Audio Intelligence Pipeline:** Faster-Whisper (`1.2.1` / `ctranslate2 4.8.5`, CPU `int8`, `models/whisper_tiny/` installed locally; auto-substitutes cleanly when `base` is configured) + Silero VAD + PANNs `CNN14` on CPU (`models/Cnn14_mAP0.431.pth`)
- **Persistence Layer:** 4 SQLite WAL databases (`database/investigation_master.db` v19, `outputs/event_reconstruction.db`, `outputs/cross_camera_links.db`, `outputs/evidence_graph_relationships.db`) with fail-closed case isolation (`ui/case_scope.py`)
- **Knowledge Graph & 3D Rendering:** NetworkX (`3.6.1`) + offline **Cytoscape.js** (with legacy PyVis toggle); headless **Blender 5.3.0** compiling deterministic specs into GLB for offline **Three.js r128** inspection
- **Reporting Engine:** ReportLab (`5.1.0`) forensic PDF dossiers (`services/reports/report_generator.py`, `services/forensics/report.py`)

---

## 3. Navigation & Operational Workspaces (`24` Registered Pages across `12` Groups)

| Navigation Group | Pages (`ui/pages/`) | Implemented Role |
|---|---|---|
| **Platform** | `landing.py` | Welcome hub, workspace routing, static domain preview cards |
| **Workspaces** | `find_workspace.py`, `protect_workspace.py` | **FIND** (`HOME` active; `SHOP` gated Inactive / Coming Soon) and **PROTECT** (`RECORDED` simulation / `LIVE` RTSP client) |
| **Investigate · Case & Evidence** | `dashboard.py`, `evidence_upload.py`, `repository.py` | Case selection/metrics, chunked streaming upload + Upload Integrity Options A/B/C, Unified Evidence Library |
| **Investigate · Forensics 2.0** | `forensic_integrity.py`, `acoustic_forensics.py`, `coverage_analysis.py`, `hypothesis_lab.py`, `enhancement_studio.py`, `document_forensics.py` | 11-test Video Forensics + Frame Examiner + Image ELA, Acoustic & Audio Integrity, Blind-Spot Coverage, Hypothesis Stance Lab, Non-Destructive Enhancement Copies, Document Regex Screening (no OCR runtime installed) |
| **Investigate · Visual Intel** | `cctv_analysis.py`, `image_evidence.py` | Gatekeeper-checked YOLOv8n + ByteTrack CCTV detection and crime-scene photo analysis |
| **Investigate · Audio Intel** | `audio_analysis.py` | Faster-Whisper transcription/translation, hotword vocabulary, speech regions (Silero VAD), channel/stereo splits, call/mention analysis |
| **Investigate · Network & Graph** | `evidence_graph.py` | Case-isolated or single-source `MultiDiGraph` (Cytoscape.js), `g_review_status` filter, saved views, Over-Time activity |
| **Investigate · Correlation** | `event_timeline.py`, `workstation.py` | Multi-clock event timeline (`SHARED_CLOCK` vs `ANCHORED`), split-pane workstation, cross-camera/modal comparison |
| **Investigate · 3D Reconstruction** | `incident_reconstruction.py` | Evidence-driven Blender/Three.js 3D (`calibration`, `10 Hz` dense trajectories), Narrative/Voice Hybrid 3D, rule-based Evidence QA |
| **Investigate · Review & Reports** | `review.py`, `reports.py` | Case-scoped human review (self-declared reviewer identity `C1`/`C3`), custody seals (`sha256-chain-v1`), PDF & CSV export |
| **Future Vision** | `future_vision.py` | Static proposal UI (**TRACE-AI SENTINEL**: `ANTI-CRIME`, `SAFETY`, `FOODBRIDGE`, `CSEV`, `C1`–`C15`, `F1`–`F9`; reads/writes zero data) |
| **Quality & Admin** | `evaluation.py`, `settings.py` | Recorded benchmarks, system/GPU status, verified camera clock anchors, sound-based AV alignment, job status |

*(Legacy note: `ui/pages/media_authenticity.py` remains on disk as an unregistered orphan module outside navigation.)*

---

## 4. Demonstration Walkthrough (Clean-State Safe Flow)

1. **Create a Case (`Platform Hub` or `Evidence upload`):** Open a new investigation (`TRACE_AI_SEED_DEMO_FIXTURES` is off by default for clean demos) and verify the active case banner in the sidebar HUD.
2. **Upload & Integrity (`Evidence upload`):** Upload a video (`MP4`/`AVI`/`MOV`/`MKV`); `safe_upload.py` streams to `.tracepart` with incremental SHA-256, registers Gatekeeper lifecycle, and queues the 11-test forensic core. Inspect **Upload Integrity Options A, B, and C** separately as needed.
3. **Forensic Check & Custody Seal (`Forensic integrity check` / `Evidence upload`):** Review 11-test findings (`NO_ANOMALY`, `POTENTIAL_TAMPERING`, `HIGH_CONCERN`, or `INCONCLUSIVE`), verify disk SHA-256 consistency, and generate a local `sha256-chain-v1` seal on the custody record.
4. **Analyse (`CCTV analysis` / `Audio analysis` / `FIND`):** Run Gatekeeper-cleared detection, Whisper `tiny` audio transcription + VAD speech regions, or test FIND `HOME` search and `"Send to an investigation"`.
5. **Anchor, Graph & 3D (`Settings` -> `Evidence graph` -> `Incident reconstruction`):** Set verified recording start times (or sound alignment), inspect the Cytoscape.js graph with independent epistemic classes (`OBSERVED`, `ESTIMATED`, `INFERRED`, `HYPOTHETICAL`), compile a calibrated or narrative Blender 5.3 scene, and play it in Three.js r128.
6. **Review & Report (`Investigator review` -> `Investigation reports`):** Record review decisions under a self-declared reviewer name (never altering epistemic class) and export a ReportLab PDF dossier + CSV audit trail.

---

## 5. Existing Synthetic/Benchmark Evaluation (Planned Real-World CCTV Validation Not Yet Performed)

> **Important Disclosure:** `outputs/evaluation/scenario/` previously contained script-generated labels rather than human annotations and is excluded from ground-truth claims. The metrics below reflect **Existing Synthetic/Benchmark Evaluation** from offline datasets and lab scripts ([TRACE_AI_BENCHMARK_REPORT.md](TRACE_AI_BENCHMARK_REPORT.md), [TRACE_AI_MODEL_EVALUATION.md](TRACE_AI_MODEL_EVALUATION.md)). **Our planned real-world CCTV footage validation has not yet been performed.**

| Benchmark Suite | Dataset / Scope | Measured Result | Key Boundary |
|---|---|---|---|
| **`find_v2` T1 Class Queries** (`2026-12-01`) | `coco128` original (`n = 31`) | FIND mAP `0.621`, `P@1=0.903`, `FP@10=0.71`; degraded mAP `0.389`–`0.430`; negative controls `5/5` refused | `coco128` overlaps COCO `train2017` |
| **`find_v2` T2 Detection** (`2026-12-01`) | `coco128` (`126` images, `929` boxes × 5 conditions) | Original `P=0.725`, `R=0.502`; small (`<32px`) `R=0.211` original / `0.056` under blur | Low recall on tiny/blurred objects |
| **`find_v1` Trackers** (`2026-11-30`) | 11 synthetic FIND clips (`C01`–`C11`) | ByteTrack `F1=0.604`, BoT-SORT `F1=0.663`, OC-SORT `F1=0.607` | Drawn shapes (`backpack`/`suitcase` `0%` recall) |
| **`find_v2` T3 Re-ID** (`2026-12-01`) | `Market-1501` (`n = 3,362`, 6 cameras) | `OSNet-x1.0` Rank-1 `0.570` / mAP `0.304` vs FIND HSV histogram `0.024` / `0.007` | People only; OSNet not integrated into FIND |
| **Tamper Lab** (`2026-11-24`) | 35 controlled edits of 5 clips | `0/10` false alarms on originals/re-encodes; `60%` overall edit detection; `0/5` continuous-PTS re-encoded deletions | Re-encoded deletions remain a blind spot |
| **Audio Events** (`2026-11-24`) | ESC-50 (`40` glass break / `245` other) | `PANNs CNN14`: AP `0.971`; threshold `0.30`: `P=1.00`, `R=0.775` | Gunshot unmeasured; acoustic rules uncalibrated |
| **3D Compile** (`2026-11-27`) | `CAM-01` (4 tracks, 101 samples) | `draft` `4.5s` (`0.26 MB`), `standard` `13.0s` (`3.5 MB`), `high` `14.1s` (`5.0 MB`); glTF Validator `0` errors | Uncalibrated rooms render on schematic floors |

---

## 6. Technical Design Rationale (Viva & Review FAQ)

### Q1: Why YOLOv8n + ByteTrack instead of DeepSORT or FairMOT?
1. **VRAM Separation (4 GB Ceiling):** ByteTrack associates boxes via Kalman filtering and two-stage IoU matching without computing per-frame Re-ID embeddings on every crop during decoding.
2. **Low-Score Occlusion Retention:** Retaining second-tier detections mitigates track fragmentation during partial occlusion without VRAM thrashing.
3. **Serialized GPU Budget:** Paired with `services/gpu_coordinator.py`, peak GPU batch work stays capped at 1 active slot with CPU fallback when free VRAM drops below `400 MB`.

### Q2: Why OSNet (MSMT17) instead of facial recognition?
1. **Standing Ethical Constraint (`D8`):** TRACE-AI strictly forbids facial recognition, biometric speaker identification, and automatic identity assignment. Low-resolution CCTV faces (`<20×20 px`) are also unreliable.
2. **Anonymous Phenotypic Appearance Similarity:** `OSNet-x1.0` produces similarity leads (`ESTIMATED`/`INFERRED`) gated by human review and camera transit bounds.

### Q3: How does TRACE-AI prevent impossible cross-camera timelines?
1. **`Timebase` Separation:** Unanchored recordings stay on source-relative clocks (`source-relative`) and are never compared temporally against other cameras.
2. **Transit Bounds & Contradictions:** When clocks are anchored, `camera_transitions` `[min_transit, max_transit]` and `Evidence Graph` contradiction rules (`Location-Simultaneity`, `Category Mismatch`, `Decision Conflict`, `Transit Window Violation`, `Temporal Impossibility`) surface discrepancies rather than asserting false links.

### Q4: What does SHA-256 prove — and NOT prove — in TRACE-AI?
1. **What it establishes:** Incremental intake hashing confirms byte-level integrity *from the moment of ingestion into TRACE-AI onward* (plus local `sha256-chain-v1` custody seal verification on `chain_of_custody_events`).
2. **What it never establishes:** It cannot prove pre-upload authenticity, replace signed external WORM storage, or make `audit_logs` (a plain SQLite table) cryptographically immutable.

### Q5: What is the actual scope of PROTECT and SENTINEL?
- **PROTECT:** Supports `RECORDED` simulation replay and a `LIVE` OpenCV RTSP client + `BoundedCameraMonitor` health checks, emitting strictly **`LOGGED_LOCAL`** (`IN_APP`/`SUPERVISOR_CONSOLE`) or **`SIMULATED`** notifications (`C2`). Physical multi-camera RTSP hardware has **`NOT EXECUTED`**, custom firearm weights are absent, and autonomous emergency dispatch is disabled.
- **Future Vision — SENTINEL (`ANTI-CRIME`, `SAFETY`, `FOODBRIDGE`, `CSEV`):** Static conceptual specifications and human-oversight workflows displayed for roadmap review; zero runtime code, zero cloud vault, and zero operational deployment exist today.
