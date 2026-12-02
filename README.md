# TRACE-AI — AI Crime Scene & CCTV Investigation Assistant

> **Local, single-user multimodal forensic decision-support platform combining recorded object discovery (`FIND`), structured digital forensics & 3D incident reconstruction (`INVESTIGATE`), local-only camera monitoring (`PROTECT`), and the conceptual roadmap (`Future Vision — TRACE-AI SENTINEL`).**

**Standing Principle:** *AI proposes; human investigators decide.* TRACE-AI never performs facial recognition, biometric speaker identification, autonomous law-enforcement dispatch, or guilt attribution. Every automated detection, tracking link, acoustic indicator, and 3D reconstruction carries explicit provenance and epistemic classification for human verification against the original evidence.

---

## Table of Contents
1. [Problem Statement & Motivation](#1-problem-statement--motivation)
2. [Objectives & Intended Users](#2-objectives--intended-users)
3. [Complete System Architecture](#3-complete-system-architecture)
4. [Operational Workspaces: FIND, INVESTIGATE & PROTECT](#4-operational-workspaces-find-investigate--protect)
5. [Digital Forensics 2.0 & Six Forensic Workstations](#5-digital-forensics-20-six-forensic-workstations--upload-integrity)
6. [Unified Evidence Management, Case Isolation & Chain of Custody](#6-unified-evidence-management-case-isolation--chain-of-custody)
7. [Evidence Graph, Event Timeline & Incident Correlation](#7-evidence-graph-event-timeline--incident-correlation)
8. [Audio, Video, Image & Document Intelligence](#8-audio-video-image--document-intelligence)
9. [Hybrid & Evidence-Driven 3D Reconstruction](#9-hybrid--evidence-driven-3d-reconstruction)
10. [AI/ML Models & Technology Stack](#10-aiml-models--technology-stack)
11. [Database & Storage Architecture](#11-database--storage-architecture)
12. [Future Vision — TRACE-AI SENTINEL (`ANTI-CRIME`, `SAFETY`, `FOODBRIDGE`, `CSEV`)](#12-future-vision--trace-ai-sentinel)
13. [Key Cross-Module Workflows](#13-key-cross-module-workflows)
14. [Installation, Requirements & Application Startup](#14-installation-requirements--application-startup)
15. [Testing & Benchmark Results](#15-testing--benchmark-results)
16. [Strict Feature-Status Matrix](#16-strict-feature-status-matrix)
17. [Security, Privacy, Known Limitations & Roadmap](#17-security-privacy-known-limitations--roadmap)

---

## 1. Problem Statement & Motivation

Digital CCTV, smartphone recordings, dispatch audio, and photographic evidence are frequently fragmented across ad-hoc folders, uncalibrated device clocks, and proprietary player exports. Investigators reviewing multi-source material face recurring technical risks:
- Silent file alteration or re-encoding masked by ordinary container headers.
- Clock skew between independent cameras causing physically impossible or reversed timelines.
- Conflation of unverified AI detections with direct pixel observations, or accidental cross-case contamination across shared folders.
- Missing visual context when tracking suspects or belongings across non-overlapping cameras.

TRACE-AI addresses these problems inside a strict **local-first, fail-closed, provenance-preserving environment** designed and resource-tuned for a single Windows workstation (reference hardware: **AMD Ryzen 7, 16 GB RAM, NVIDIA RTX 3050 Laptop 4 GB VRAM**).

---

## 2. Objectives & Intended Users

- **Primary intended use:** Academic, research, and single-user local investigative demonstration (`C1`/`D3` standing design scope — single-user desktop console without multi-user login or remote API exposure).
- **Intended users:** Student researchers, forensic workflow demonstrators, CCTV analysts, and reviewers evaluating multimodal evidence linkage under strict epistemic separation (`OBSERVED`, `ESTIMATED`, `INFERRED`, `HYPOTHETICAL`).
- **Core engineering objectives:**
  1. Preserve unmodified originals at intake with incremental SHA-256 fingerprinting and quarantine isolation.
  2. Enforce hard investigation scoping so cases never read, write, or cross-contaminate one another.
  3. Separate AI proposals from human review decisions (`Approval` never changes an AI item from `ESTIMATED` to `OBSERVED`).
  4. Provide verifiable, script-backed benchmarks and isolated clone regression tests without fabricating accuracy claims.

---

## 3. Complete System Architecture

`app.py` serves as the unified Streamlit entry point (`st.navigation(..., expanded=True)` across **24 registered sidebar pages** in **12 navigation groups**; `ui/pages/media_authenticity.py` exists on disk as an unregistered orphan legacy module). At startup, `app.py` applies the dark forensic theme (`ui/theme.py`), runs additive database migrations (`storage/db_manager.py`), initializes session state (`ui/state.py`), and enforces active investigation scoping (`ui/case_scope.py`).

```mermaid
flowchart TB
    UI["Streamlit UI (app.py · 24 Pages · 12 Navigation Groups)"]
    Hub["Platform Hub (landing.py)"]
    FIND["FIND Workspace (find_workspace.py · HOME Active / SHOP Inactive)"]
    PROT["PROTECT Workspace (protect_workspace.py · RECORDED / LIVE)"]
    INV["INVESTIGATE (Case, 6 Forensics Workstations, Visual, Audio, Graph, 3D, Reports)"]
    FV["Future Vision — SENTINEL (future_vision.py · Static Proposal UI)"]

    Intake["Unified Safe Intake & Quarantine (services/media/safe_upload.py, intake.py)"]
    GK["Gatekeeper Lifecycle & Durable Jobs (services/gatekeeper/gatekeeper.py)"]
    GPU["GPU Coordinator (services/gpu_coordinator.py · 1 Batch GPU Slot -> CPU Fallback)"]

    Vis["Detection & Tracking (YOLOv8n + ByteTrack + OSNet Re-ID)"]
    For["Digital Forensics (11 Video Tests, Upload Integrity A/B/C, Image, Audio, Doc, Custody Seal)"]
    Aud["Audio Intel (Faster-Whisper CPU int8, Silero VAD, PANNs CNN14 CPU, Channel/AV Sync)"]
    Grf["Evidence Graph & Timeline (NetworkX MultiDiGraph + Cytoscape.js / PyVis)"]
    R3D["3D Reconstruction (SceneSpec v2 -> Headless Blender 5.3 -> GLB -> Three.js r128)"]

    DB[("4 SQLite WAL Databases<br/>investigation_master.db (50 tables, v19)<br/>+ 3 Auxiliary DBs under outputs/")]

    UI --> Hub & FIND & PROT & INV & FV
    FIND & PROT & INV --> Intake --> GK
    GK --> For & Vis & Aud
    Vis & R3D --> GPU
    Vis & Aud & For --> Grf --> R3D
    For & Vis & Aud & Grf & R3D & GK --> DB
```

### Repository Layout

| Path | Role |
|---|---|
| `app.py` | Streamlit entry point, theme setup, `db_manager.init_database()`, HUD, 24-page navigation |
| `core/` | Central paths/defaults (`config.py`), strict epistemic classes (`provenance.py`), clock basis logic (`timebase.py`) |
| `storage/` | SQLite WAL manager + migrations v1–v19 (+ gated M20) (`db_manager.py`), connection helpers (`sqlite_utils.py`), forensic storage (`forensic_store.py`), backup/cross-DB checks (`backup_and_integrity.py`, `cross_db_integrity.py`) |
| `services/gatekeeper/` | 11-state evidence lifecycle (`UPLOADED` → `PROCESSED` / `QUARANTINED`), SHA-256 authorization, durable jobs |
| `services/media/` | Chunked `.tracepart` streaming upload (`safe_upload.py`), unified `ingest_evidence()` (`intake.py`), media utilities, cache isolation (`cache_isolation.py`) |
| `services/upload_integrity/` | Standalone Evidence Upload Options A (Digital Forensics Workflow), B (Standard Export Check), C (Advanced Source Integrity) |
| `services/forensics/` | 11-test video core (`examination.py`, `video_tests.py`, `audio_tests.py`, `probe.py`, `frame_features.py`, `findings.py`, `frame_examiner.py`, `report.py`), `unified_orchestrator.py`, `panns.py`, `image_forensics.py`, `audio_examination.py`, `coverage_analyzer.py`, `hypothesis_lab.py`, `enhancement_studio.py`, `document_forensics.py`, `ocr_engine.py`, `custody_seal.py`, legacy `authenticity.py` wrapper |
| `services/detection/` | `yolov8n.pt` object detection + fresh-instance ByteTrack/BoT-SORT/OC-SORT tracking (`yolo_detector.py`), background CCTV jobs (`cctv_jobs.py`) |
| `services/audio/` | Faster-Whisper (`whisper_transcriber.py`, `batch_transcription.py`), Silero VAD (`speech_regions.py`), PANNs/spectrograms (`acoustic_forensics.py`), stereo/call/MFCC/mention/AV-sync (`channel_analysis.py`, `call_analysis.py`, `speaker_segments.py`, `conversation_intel.py`, `transcript_mentions.py`, `transcript_topics.py`, `av_alignment.py`) |
| `services/find/` | Background FIND worker + restart persistence (`finder_engine.py`), motion gating (`motion_gate.py`), fragment linking (`track_continuity.py`), case import (`find_import.py`) |
| `services/protect/` | Live/Simulation camera wall & threat evaluation (`protect_engine.py`), bounded monitor (`live_monitor.py`), temporal risk engine (`threat_engine.py`), weapon stub/COCO guard (`weapon_detector.py`) |
| `services/events/` | Candidate event reconstruction (`event_reconstruction.py`) and multi-clock timeline sources (`timeline_sources.py`) |
| `services/correlation/` | OSNet Re-ID (`reid.py`), track/event association (`track_association.py`, `cross_camera_linking.py`), cross-modal graph proposals (`cross_modal_correlation.py`) |
| `services/evidence_graph/` | `nx.MultiDiGraph` builder across 4 DBs (`engine.py`), schema (`schema.py`), analytics (`analysis.py`), saved views (`workspaces.py`), vocabulary (`vocabulary.py`), Cytoscape/PyVis adapter (`visualization.py`) |
| `services/reconstruction/` | `SceneSpec v2` (`scene_spec.py`), homography calibration (`calibration.py`), dense tracking (`trajectory.py`), Blender CLI runner (`blender_scene_compiler.py`), durable registry/compare (`reconstruction_registry.py`, `spec_compare.py`), hybrid/narrative/voice/QA (`cctv_spatial_extractor.py`, `narrative_parser.py`, `voice_input.py`, `hybrid_correlator.py`, `scene_builder.py`, `query_engine.py`) |
| `services/reports/` | Case-scoped ReportLab PDF dossier and CSV exporter (`report_generator.py`) |
| `services/search/` | Structured investigation search (`evidence_search_engine.py`) |
| `services/evidence_library.py` | Consolidated case evidence identity resolver reconciling intake, FIND import, and PROTECT import |
| `services/gpu_coordinator.py` | Serialized GPU slot arbitration (`TRACE_AI_GPU_BATCH_SLOTS=1`) with free-VRAM CPU fallback (`400 MB`) |
| `ui/` | Shared theme (`theme.py`), components (`components.py`), session state (`state.py`), case scope (`case_scope.py`), 25 page modules under `ui/pages/`, reusable views under `ui/views/`, Three.js viewers (`ui/components_3d/`), Cytoscape viewer (`ui/components_graph/`), and Future Vision static modules (`ui/future_vision/`) |
| `scripts/` | Headless Blender 5.3 scene compiler (`blender_compile_scene.py`), scene/avatar asset builders (`blender_build_demo.py`, `blender_build_envs.py`), dry-run-first demo cleanup tool (`cleanup_demo_data.py`) |
| `evaluation/` | Detection, Re-ID, tamper lab, audio events, throughput, 3D compile, graph scale, and `find_benchmark` (`v1` & `v2`) |
| `tests/` | `107` `test_*.py` suites (`700` `def test_*` methods; isolated temp DBs + `tests/fixtures/legacy_live_snapshot/`) |

---

## 4. Operational Workspaces: FIND, INVESTIGATE & PROTECT

### A. FIND (`ui/pages/find_workspace.py`, `services/find/*`)
- **HOME Mode (Implemented / Active):** Guided 4-step workflow for recorded home CCTV footage (`Select/Upload Footage` → `Natural Language / Target Query` → `Background Search & Progress` → `Sightings Timeline, Last Visible Appearance & Import`).
  - **Query Resolution (`KI-21` Fixed):** Normalizes natural language (`describe_query()`) against the 80 COCO classes + compound-head guards (`car keys` does not match standalone `car`). Proxy mappings (e.g., `keys` → `remote`/`scissors`) are disabled by default behind an explicit opt-in checkbox (`allow_proxy=True`). Unsupported classes return `UNSUPPORTED_CLASS` with zero results.
  - **Reference-Photo Similarity:** Uses HSV color-histogram correlation (`compute_image_similarity()`, returning `None` on failure, never mixed with YOLO `detector_confidence`).
  - **Background Execution & Continuity:** Runs in a single-worker executor with immutable `FindExecutionContext`, cooperative cancellation, atomic JSON job tracking under `outputs/find_jobs/` (survives restarts -> marks dead jobs `INTERRUPTED`), opt-in static-frame skipping (`MotionGate`), and post-hoc fragment grouping (`track_continuity.py`).
  - **Case Bridge (`find_import.py`):** Hash-verified import of FIND footage + sightings as `Pending` observations into an active `INVESTIGATE` case without copying raw footage.
- **SHOP Mode (Officially Inactive / Coming Soon):** UI button is disabled and `finder_engine.py` explicitly raises `ValueError` until a formal requirement specification is approved.

### B. INVESTIGATE (`ui/pages/*`, `ui/views/*`)
Multi-page case-scoped workspace organized into: Case Dashboard, Evidence Upload, Evidence Repository, Six Forensics 2.0 Workstations, Visual Intel (CCTV & Image Analysis), Audio Intel, Evidence Graph, Multi-Camera Correlation & Event Timeline, Hybrid/Evidence 3D Reconstruction, Investigator Review, and Investigation Reports.

### C. PROTECT (`ui/pages/protect_workspace.py`, `ui/views/protect/*`, `services/protect/*`)
- **Simulation Mode (`RECORDED`, Active & Tested in Software):** Replays active-case recordings (`CAM-SIM-CASE`) or sandbox uploads (`CAM-SIM-01`) with single-frame scrubbing, `Quick Sweep`, and `Progressive Run`. Acoustic impulse events (`acoustic_forensics.py`) trigger `[SIMULATION]` alerts only on measured transients (confidence reported as unmeasured `NO_MODEL_CONFIDENCE`).
- **Live Camera Mode (`LIVE`, Implemented in Software, Hardware `NOT EXECUTED`):** Supports RTSP/IP/NVR streams via OpenCV with bounded open/read timeouts, TCP pre-checks, credential masking (`mask_rtsp_credentials()`), and bounded drop-oldest queue inspection via `BoundedCameraMonitor(maxlen=32)` for blackout/flat-field/freeze health telemetry. Monitoring executes via repeated bounded UI passes while the page stays open (not a standalone OS daemon). Live audio from RTSP is not implemented.
- **Rules Supported:** `ZONE_INTRUSION` (polygon + bottom-center + dwell), `SCHEDULE_ENTRY` (local clock window), `CROWD_SURGE`, `CAMERA_TAMPERING`, `CONFRONTATION` (person center distance heuristic), `WEAPON_LIKE` (COCO-80 `knife`/`scissors`/`baseball bat` only — custom `yolov8_weapons.pt` is absent and `weapon_detector.evaluate_weapon_candidates()` has no callers), and `ABANDONED_OBJECT`. No rule has measured field precision/recall.
- **Notifications & Escalation (`C2` Standing Decision):** **Local-only.** Writes strictly `LOGGED_LOCAL` (`IN_APP` / `SUPERVISOR_CONSOLE`) or `SIMULATED` (`SIMULATION_SANDBOX`). Zero email, SMS, webhook, or emergency-dispatch integrations exist. Confirmed snapshots/clips can be imported into an `INVESTIGATE` case via `import_protect_alert_to_investigate()`.

---

## 5. Digital Forensics 2.0, Six Forensic Workstations & Upload Integrity

### Core 11-Test Video Integrity Pipeline (`services/forensics/examination.py`)
Queued automatically via Gatekeeper in a background `ThreadPoolExecutor` (`WorkerExecutionContext` + `scoped_master_db()`):

| # | Check | What It Inspects |
|---|---|---|
| 1 | SHA-256 Integrity | Hash at intake, pre-analysis, and on demand (mismatch logged & quarantined independently) |
| 2 | Container & Metadata | PyAV stream properties, encoder tags, self-reported creation time |
| 3 | Frame Continuity | Decoded vs packet count and frozen segments within moving scenes |
| 4 | Duplicate Frames | Perceptual-hash candidates confirmed at pixel level on moving sequences |
| 5 | Timestamps | Presentation-order PTS gaps, decode-order anomalies, duplicate PTS, VFR flags |
| 6 | Compression | Keyframe cadence and encoding-regime shifts |
| 7 | Tampering Indicators | Abrupt scene cuts, corroborated splices, and inserted foreign segments |
| 8 | Audio Stream | Digital-silence dropouts, DC/level steps, audio PTS gaps, PANNs CNN14 sound labels (unverified) |
| 9 | A/V Sync | Stream start-offset and duration mismatch (not content lip-sync) |
| 10 | Media Review | Extracts full-resolution before/at/after frames + Frame Examiner enhanced PNG copies |
| 11 | Coverage Gaps | Timestamp discontinuities and blank/obstructed segments inside the file |

**Canonical Outcomes:** `NO_ANOMALY`, `POTENTIAL_TAMPERING`, `HIGH_CONCERN`, `INCONCLUSIVE`. *No anomaly detected never proves a file is authentic.*

### Six Dedicated Forensics Workstations (`Investigate · Forensics 2.0`)
1. **Forensic Integrity Check (`forensic_integrity.py`)** + **Frame Examiner** (`frame_examiner.py`) + **Image Forensics** (`image_forensics.py`: EXIF, JPEG quantization tables, ELA `q=90`, Laplacian noise-variance map).
2. **Advanced Acoustic Forensics (`acoustic_forensics.py`)**: Waveforms, Mel-spectrograms, rule-based transients, and `audio_examination.py` v1.0.0 integrity audit (Silero VAD noise floor, spectral discontinuities, digital silence, duplicate segments, append-only `.reviewer_notes.jsonl`).
3. **Camera Blind-Spots & Gaps (`coverage_analysis.py`)**: Intra-recording obstructions/gaps, anchored multi-camera coverage gaps, and unmonitored cross-camera transit gaps (`camera_coverage_gaps`).
4. **Investigative Hypothesis Lab (`hypothesis_lab.py`)**: Formulate hypotheses (`H1`/`H2`), score keyword/negation stances across case observations and acoustic events (`SUPPORTING` / `CONTRADICTING`). Heuristic text-overlap lead, not probabilistic proof.
5. **Forensic Enhancement Studio (`enhancement_studio.py`)**: Gatekeeper-checked non-destructive image copies (`LOW_LIGHT` CLAHE + Multi-Scale Retinex, `SHARPEN`, `DENOISE`, `COMPOSITE_FORENSIC`) stored in `outputs/enhanced_media/` with dual source/copy SHA-256 logs. (STFT `reduce_audio_noise()` exists in service code but is not exposed on the UI page.)
6. **Document & Artifact Forensics (`document_forensics.py`)**: EXIF metadata, layout region segmentation (`MORPH_GRADIENT` + Otsu), regex entity parsing (dates, times, amounts, phones, ID codes), typology tagging, and manual transcription override. (`ocr_engine.py` targets `rapidocr_onnxruntime`, which is **not installed** in `.venv`.)

### Unified Orchestrator & Isolated Upload Integrity (`Options A / B / C`)
- `services/forensics/unified_orchestrator.py`: Gatekeeper-checked cross-modality coordinator using `CONTROLLED_STATUSES` (`PASS`, `FAIL`, `WARNING`, `NOT APPLICABLE`, `NOT EXECUTED`, `PENDING`) for CCTV, Photo, Audio, and Document sources.
- `services/upload_integrity/` (exposed cleanly in `ui/pages/evidence_upload.py`):
  - **Option A (`digital_forensics_workflow.py`):** Controlled 7-protocol progression reusing all 6 workstations non-blockingly (`P1` Acquisition + `P2` Integrity Core mandatory).
  - **Option B (`standard_export_check.py`):** PyAV export-profile inspection & comparison (container, codecs, resolution, FPS, GOP cadence, bitrate, A/V offset).
  - **Option C (`advanced_source_integrity.py`):** Deeper temporal/structural forensics across three modes (`submitted_only`, `verified_reference_profile`, `original_recording_comparison`), detecting dHash frame-order reversals and uniform-PTS structural jumps.

---

## 6. Unified Evidence Management, Case Isolation & Chain of Custody

- **Streaming Safe Upload (`services/media/safe_upload.py`)**: Writes incoming bytes in `1 MiB` chunks to `.<uuid>.tracepart` while computing incremental SHA-256, calls `flush()` + `os.fsync()`, performs atomic `os.replace()`, enforces `TRACE_AI_MAX_UPLOAD_MB` (default `2048 MB`), and never overwrites existing files. *(Note: Streamlit's `st.file_uploader` still buffers uploads in Python memory before handing bytes to `stream_upload_to_disk()`.)*
- **Unified Intake (`services/media/intake.py`) & Quarantine**: Same intake contract (`ingest_evidence()`) handles INVESTIGATE uploads, FIND clips/photos, PROTECT simulation clips, and developer sample loaders. Duplicate hashes within the same case are flagged; duplicates belonging to another case are refused without revealing foreign case metadata. Unreadable/corrupt videos are moved unchanged to `outputs/quarantine/<YYYYMMDD>/` with `.rejection.json`.
- **Gatekeeper Lifecycle (`services/gatekeeper/gatekeeper.py`)**: 11 states with enforced transitions and `authorize_operation()` verification of case membership, lifecycle status, readable container, and disk SHA-256 before analysis.
- **Chain of Custody & Seals (`services/forensics/custody_seal.py`)**: Custody transitions append to `chain_of_custody_events`. Investigators can generate an append-only `sha256-chain-v1` custody seal file under `outputs/custody_seals/<case>.jsonl` (`INTACT` / `ALTERED` / `NO_SEAL`), verified inside the UI and printed in PDF reports. *A local file seal is not a third-party digital signature; exported reports should be stored separately.*
- **Unified Evidence Library (`services/evidence_library.py`, `ui/pages/repository.py`)**: Consolidated read-only registry reconciling original files across `INVESTIGATE`, `FIND` import, and `PROTECT` import routes alongside derivatives (`outputs/cache/...`).
- **Fail-Closed Case Isolation (`ui/case_scope.py`, `storage/db_manager.py`)**: Every read/write service validates active case ownership (`assert_source_in_case`, `assert_observation_in_case`, `assert_derivative_in_case`, `records_span_cases`). Deletion snapshots human reviews into `preserved_review_history` and keeps original files untouched on disk.

---

## 7. Evidence Graph, Event Timeline & Incident Correlation

- **Evidence Graph (`services/evidence_graph/`, `ui/components_graph/cytoscape_viewer.py`):**
  - Builds a case-isolated (or single-video-isolated) `networkx.MultiDiGraph` across all 4 SQLite databases plus `forensic_examinations`, `protect_alerts`, `find_searches`, `reconstruction_registry`, `audio_speakers`, and `call_analysis`. Reports broken/missing references transparently in `eg.broken_references`.
  - **18 Node Types & 24 Relationship Types** (`schema.py`), strict 4-class provenance (`OBSERVED`, `ESTIMATED`, `INFERRED`, `HYPOTHETICAL`) kept strictly independent from `review_status` and `conflict_status` (`core/provenance.py`).
  - **Visualization & Controls:** Default interactive **Cytoscape.js** canvas (`cytoscape.min.js` bundled offline) with optional PyVis toggle, `g_review_status` filtering, edge line-style review encoding, 1/2-hop neighborhood focus, saved versioned workspace views (`workspaces.py`), *"Over time"* timeline histogram tab, contradiction radar, and standalone HTML / GraphML / CSV export.
  - **Analytics (`analysis.py`):** Read-only memoized BFS paths, Louvain communities, structural centrality (`degree`, `closeness`, sampled `betweenness` excluding cameras/files), Adamic-Adar `link_proposals()` (proposals only), and `isolated_evidence()`.
- **Event Timeline & Clock Alignment (`core/timebase.py`, `services/events/`):** Groups observations per source into `reconstructed_events` (`event_reconstruction.db`), merges `acoustic_events` and `protect_alerts` (`timeline_sources.py`) while separating `SHARED_CLOCK`, investigator `ANCHORED` wall-clock time, and unverified PROTECT pass clocks (`unanchored` recordings are never temporally compared).
- **Cross-Camera & Cross-Modal Correlation (`services/correlation/`):** Proposes tentative `POSSIBLY_SAME_OBJECT` / `CROSSED_CAMERA` links (via `OSNet-x1.0` cosine similarity + camera transit window checks) and `HEARD_DURING` / `SUPPORTS` audio-visual links. All links start `Pending` and forbid cross-case pairing.

---

## 8. Audio, Video, Image & Document Intelligence

- **Video Intelligence:** `yolov8n.pt` (80 COCO classes, default `imgsz=640`, `conf>=0.25`) + per-video fresh `ByteTrack` (also `BoT-SORT`/`OC-SORT`), H.264 browser-playable conversion via PyAV, HSV crop color estimation, and CUDA->CPU fallback coordination (`services/gpu_coordinator.py`).
- **Audio Intelligence (`services/audio/*`, `services/forensics/*`):**
  - *Implemented:* **Faster-Whisper** on CPU (`int8`) with English translation, word timings, investigator vocabulary hotwords (`models/whisper_tiny/` installed locally; auto-substitutes cleanly when `base` is requested); **PANNs CNN14** on CPU (`32 kHz`, 527 AudioSet classes grouped into security categories); **Silero VAD** speech segmentation + per-region SNR + per-region Whisper language guessing (`>= 1.0s`) + same-file CCTV co-occurrence listing; PyAV lossless planar stereo/channel correlation (`channel_analysis.py`); cross-device 10 ms onset alignment (`av_alignment.py`); spectrogram/waveform transient extraction; rule-based entity/topic extraction (`transcript_mentions.py`, `call_analysis.py`).
  - *Partially implemented:* Unvalidated 38-D MFCC k-means speaker segmentation (`speaker_segments.py`, never identities) and unexposed STFT `reduce_audio_noise()`.
  - *Not implemented / Prohibited:* ENF analysis (`NOT_IMPLEMENTED`), synthetic speech / replay spoofing (`NOT_EXAMINED`, no approved model), and speaker identification (`D8` prohibited).
- **Image Intelligence:** YOLO photo detection, EXIF metadata extraction, JPEG quantization inspection, ELA, Laplacian noise variance, and non-destructive forensic copy enhancements.
- **Document Intelligence:** Layout region segmentation (`OpenCV`), EXIF screening, regex reference/date/amount/phone parsing, typology classification, and manual transcription override. (`RapidOCR` adapter exists in `ocr_engine.py`, runtime dependency not installed.)

---

## 9. Hybrid & Evidence-Driven 3D Reconstruction

TRACE-AI compiles deterministic 3D scenes out-of-process using **Blender 5.3.0** (`scripts/blender_compile_scene.py`) and renders them offline in **Three.js r128** (`three.min.js`, `OrbitControls.js`, `GLTFLoader.js`, `SkeletonUtils.js`):

1. **Evidence-Driven 3D (`ui/views/reconstruction_3d_view.py`, `ui/components_3d/forensic_viewer.py`):**
   - `calibration.py`: 4+ point floor homography (`measured` vs `assumed_reference`) with metric uncertainty bounds (`FOOT_PIXEL_SIGMA = 6.0`); resolution-mismatched or uncalibrated cameras drop back cleanly to labelled schematic floors.
   - `trajectory.py`: Re-runs YOLOv8n + ByteTrack at up to `10 Hz` over Gatekeeper-verified originals only if dense tracking reproduces stored evidence (`>= 80%` IoU `>= 0.5`).
   - `scene_spec.py` (`SPEC_VERSION = 2`): Emits neutral mannequin paths hiding avatars across gaps `> 2.5s`, preserving unanchored clocks, and caching compiled GLBs (`outputs/blender_scenes/`) by `(spec_hash, compiler_hash)`. `reconstruction_registry.py` keeps versioned JSONL history (`R3D-*`), with scene diff comparison (`spec_compare.py`).
2. **Hybrid Narrative / Voice / CCTV 3D (`ui/views/hybrid_3d_view.py`, `ui/components_3d/detroit_viewer.py`):**
   - Combines `narrative_parser.py` (doorway-aware location keyword inheritance), `voice_input.py`, `scene_builder.py`, and `cctv_spatial_extractor.py` (`HYPOTHETICAL` / `INFERRED` labels preserved distinctly from `ESTIMATED` CCTV tracks).
   - Measures Blender 5.3.0 `human_civilian.glb` rig speed & `Idle` sole-contact floor offsets (`z = 0`), places narrative props (e.g. `prop_backpack.glb`) only when explicitly mentioned (`HYPOTHETICAL`), applies smoothstep leg easing + NLA blending, and supports keyboard playback + `3rd-Person` target tracking in `detroit_viewer.py`.
3. **Natural-Language Evidence QA (`query_engine.py`):** Rule-based vocabulary/alias question answering and timeline sequencing (*"Ask the evidence"* / *"Entity sequence"* tabs).

---

## 10. AI/ML Models & Technology Stack

Verified directly in `.venv` (`Python 3.11.9`, Windows 11, CUDA active on RTX 3050 4 GB):

| Component | Installed Version / Artifact | Role & Execution Constraints |
|---|---|---|
| Python / UI | `Python 3.11.9`, `Streamlit 1.67.0` | XSRF enabled, single-user console (`server.maxUploadSize = 2048` MB) |
| Deep Learning | `torch 2.11.0+cu126`, `torchvision 0.26.0+cu126`, `torchaudio 2.11.0+cu126` | CUDA 12.6 + CPU fallback coordinated by `gpu_coordinator.py` |
| Object Detection & Tracking | `ultralytics 8.4.203` (`models/yolov8n.pt`, 6.5 MB) | 80 COCO classes, `ByteTrack` default (`BoT-SORT`/`OC-SORT` optional), CUDA or CPU |
| Cross-Camera Re-ID | `models/osnet_x1_0_msmt17.pth` (11.0 MB) | Anonymous person appearance similarity in INVESTIGATE (not wired into FIND) |
| Speech Recognition & VAD | `faster-whisper 1.2.1`, `ctranslate2 4.8.5`, `models/whisper_tiny/`, Silero VAD | Runs strictly on **CPU `int8`** (`base` falls back cleanly to installed `tiny`) |
| Acoustic Classification | PANNs `CNN14` (`models/Cnn14_mAP0.431.pth`, 327.4 MB) | Plain PyTorch on **CPU**, 527 AudioSet classes mapped to 6 unverified event groups |
| Media & Imaging | `av 18.1.0` (PyAV), `cv2 5.0.0`, `Pillow 13.0.0`, `numpy 2.4.6` | Frame probing, H.264 encoding, ELA/CLAHE/Retinex, planar audio extraction |
| Graph, Reporting & System | `networkx 3.6.1`, `pyvis 0.3.2`, `Cytoscape.js`, `reportlab 5.1.0`, `pandas 3.1.1`, `psutil 7.2.2` | MultiDiGraph analytics, offline graph rendering, A4 PDF reports, process inspection |
| 3D Compilation & Rendering | **Blender 5.3.0 CLI** (external), **Three.js r128** (offline bundle) | Out-of-process GLB compilation & browser WebGL inspection |

*Note on requirements floors:* `requirements.txt` specifies minimum compatible floors (e.g., `streamlit>=1.35.0`, `pillow>=10.0.0`); the verified `.venv` runs newer versions listed above. CLIP (`ViT-B/32`) and SigLIP (`ViT-B/16`) were evaluated strictly outside `.venv` in an external benchmarking venv (`find_v2`) and are **not** installed or integrated into TRACE-AI.

---

## 11. Database & Storage Architecture

TRACE-AI persists state across **4 SQLite WAL databases** (`PRAGMA foreign_keys = ON`, commit/rollback transaction wrappers):

1. **`database/investigation_master.db`** (**Schema v19, 50 active tables**; optional M20 `case_camera_transitions` gated behind `TRACE_AI_ENABLE_MIGRATION_20=1`):
   - *Core & Custody (9):* `investigations`, `evidence_sources`, `observations`, `observation_reviews`, `preserved_review_history`, `graph_relationships`, `audit_logs`, `schema_version`, plus Gatekeeper `evidence_lifecycle`, `processing_jobs`, `gatekeeper_decisions`, `chain_of_custody_events` (12 total).
   - *Tracking & Evaluation (5):* `track_embeddings`, `track_associations`, `camera_transitions`, `gt_track_labels`, `gt_appearances`.
   - *Forensics 2.0 (12):* `media_authenticity_reports`, `media_authenticity_anomalies`, `acoustic_events`, `camera_coverage_gaps`, `hypotheses`, `hypothesis_evidence`, `enhanced_media`, `document_artifacts`, `forensic_examinations`, `forensic_test_results`, `forensic_findings`, `image_forensic_reports`.
   - *3D & Kinematics (6):* `hybrid_reconstructions`, `hybrid_events`, `hybrid_event_reviews`, `camera_calibration`, `trajectory_runs`, `track_points`.
   - *FIND (4):* `find_sessions`, `find_searches`, `find_appearances`, `find_footage`.
   - *PROTECT (11):* `protect_cameras`, `protect_rules`, `protect_events`, `protect_alerts`, `protect_notifications`, `protect_incidents`, `protect_acknowledgements`, `protect_escalations`, `protect_evidence`, `protect_review_history`, `protect_sim_footage`.
2. **`outputs/event_reconstruction.db`** (`reconstructed_events`, `event_observations`, `event_review_history`).
3. **`outputs/cross_camera_links.db`** (`camera_time_anchors`, `cross_camera_links`, `cross_camera_review_history`).
4. **`outputs/evidence_graph_relationships.db`** (`graph_relationships`, `graph_review_history`).

*Clean-State Policy:* Demo fixtures (`INV-2026-HQ-0941` and `CAM-LIVE-01..03`) are gated behind `TRACE_AI_SEED_DEMO_FIXTURES=1` (used only by tests). A clean installation initializes with zero cases, zero alerts, and only `CAM-SIM-01` / `RULE-SIM-01` simulation defaults.

---

## 12. Future Vision — TRACE-AI SENTINEL

> **Status Classification: 100% Future Vision / Proposed Research Design.** The **Future Vision — TRACE-AI SENTINEL** sidebar module (`ui/pages/future_vision.py`, `ui/future_vision/*`) renders static planning, architecture, and human-safeguard specifications across 7 tabs (*Overview*, *Anti-Crime*, *Safety*, *Advanced Intelligence*, *Shared Foundations*, *Technology & Research*, *Roadmap*). **It reads/writes zero database records, runs zero external requests, and has zero operational runtime implementation today** (aside from an interactive client-side arithmetic storage/bandwidth calculator for CSEV planning).

### A. Two Proposed SENTINEL Missions & Shared Programme
- **SENTINEL Mission 1 · `ANTI-CRIME` (`A1`–`A5` + Flagship `CSEV`):**
  - `A1` *Neighbourhood Intelligence Network (NIN)* (3 distinct graph layers: Spatial Infrastructure, Dynamic Event, Cross-Camera Track; builds conceptually on existing anonymous NetworkX/Cytoscape foundations; multi-site propagation/GIS unbuilt).
  - `A2` *Personal Asset & Vehicle Protection* (voice/NL asset rules, 5 theft progression stages, Strict vs Authorized-User modes; a third `"Normal Monitoring"` mode is explicitly **Not finalized**).
  - `A3` *Warehouse & Enterprise Asset Protection* (CCTV + inventory/RFID/access telemetry).
  - `A4` *Shared Security Intelligence Network* (human-reviewed incident patterns & hard negatives; governance/business model **Not finalized**).
  - `A5` *Crime-Pattern & Incident Correlation* (cross-case MO/spatial correlation building conceptually on existing Evidence Graph contradiction checks).
- **SENTINEL Mission 2 · `SAFETY` (`B1`–`B18` across 5 Domains):**
  1. *Home & Dependent Safety:* `B1` Smart Home & Child Safety, `B2` Elderly Safety, `B3` Pet & Visitor Safety, `B4` Child or Pet Left in Parked Vehicle, `B5` Home/Fire/Gas/Water/Environmental Hazard Intel, `B6` Pool & Playground Safety.
  2. *Community, Public & Emergency Safety:* `B7` Community Emergency Intel, `B8` Crowd Safety & Flow Intel, `B9` Ambulance & Emergency-Resource Coordination, `B10` Women's Safety (User-Controlled SOS).
  3. *Community Assistance & Humanitarian (kept strictly distinct via comparison table):* `B11` Mobile Community Assist, `B12` Neighbour-to-Neighbour Help Network, and **`B13` FOODBRIDGE — Community Food Assistance Intelligence** (humanitarian volunteer-initiated workflow with strict bans on automated homelessness/hunger profiling, facial recognition, identity inference, cross-camera tracking, permanent vulnerability profiles, or exact location exposure; governance & food-safety steps **Not finalized**).
  4. *Transport, Public-Space & Workplace Safety:* `B14` School Transportation Safety (mandatory physical end-of-route sweep), `B15` Road & Public-Space Safety, `B16` Industrial/Construction/Workplace Safety (3 sub-workflows: construction sites, forklift/machinery proximity, emergency exits).
  5. *Environmental & Biological Hazards:* `B17` Wildlife & Biological Hazard Intelligence (snakes/reptiles, scorpions, wasps — enforces human safety, no untrained capture), `B18` Water Leakage & Flood Intelligence (camera vs sensor trade-off matrix).
- **Shared Advanced Intelligence (`C1`–`C15`) & Shared Foundations (`F1`–`F9`):**
  - 15 technology roadmap enhancements spanning open-vocab search (`C1`), tracking/Re-ID (`C2`), model training (`C3`), camera management (`C4`), video/image/audio/graph/GIS/3D/PROTECT (`C5`–`C11`), RAG assistant (`C12`, unbuilt), model governance (`C13`), platform security (`C14`), and INVESTIGATE lifecycle (`C15`), supported by 9 conceptual cross-cutting foundations (`F1`–`F9`: Event, Risk, Alert Ops, Geospatial, Sensor Fusion, Voice Alert, Responder, Evidence/Audit, Model Registry), 12 binding safeguards, and 10-dimension *Computer Vision vs Physical Sensors* research analysis.

### B. Flagship Proposal · CCTV Sovereign Evidence Vault (`CSEV`, `content_csev.py`)
**Core Concept:** *"Deleting a local recording should not mean destroying the evidence."* No CSEV software, cloud bucket, KMS/HSM integration, or NVR gateway exists today.
- **12-Stage Architecture:** Registered cameras → Authenticated gateway → Scoped encryption → mTLS micro-segments → Independent CSEV cloud vault → One-hour package sealing → Hash chain + signed manifest + trusted timestamps → WORM/object lock + independent replica → Anti-deletion/tamper intelligence → Dual-control owner authorization → Scoped investigator release → TRACE-AI INVESTIGATE/Forensics intake.
- **All 7 CSEV Components (`CSEV-01`–`CSEV-07`):**
  1. `CSEV-01` *Sovereign Encryption & Owner-Controlled Access* (gateway AES-256-GCM, customer-held CMK/HSM keys, dual-control RBAC/MFA — separating confidentiality from retention lock).
  2. `CSEV-02` *Continuous Cloud Evidence Replication* (mTLS chunk streaming, encrypted local outage buffer, truthful 10-state camera upload vocabulary).
  3. `CSEV-03` *One-Hour Evidence Segmentation* (dual-layer micro-segments + chained hourly signed packages; incomplete hours flagged explicitly).
  4. `CSEV-04` *Cryptographic Recording Continuity* (hash chains, signed manifests, RFC 3161-style timestamping, monotonic sequence checks, append-only audit trail).
  5. `CSEV-05` *Anti-Deletion & Recording Tamper Intelligence* (correlates device logs, cloud ingestion, lock logs, and 18 deletion/tampering scenarios into `Confirmed system event`, `Detected technical anomaly`, `Suspected interference`, or `Inconclusive`).
  6. `CSEV-06` *Advanced Digital Forensic Verification* (connects CSEV originals directly into TRACE-AI Digital Forensics 2.0 workstations without duplicating them).
  7. `CSEV-07` *Investigator Evidence Retrieval & Secure Release* (dual custodian approval → scoped time-range decryption → signed derivative handoff into Gatekeeper).
- **Security Model, Storage Planning & Limitations:** Defines a 5-level owner authority ladder (`CEO/Owner` → `Secondary Custodian` → `Security Admin [health only, no default decryption]` → `Approved Investigator` → `Ordinary CCTV Operator [no cloud original access]`), cites DPDP Act 2023 / IT Act 2000 compliance review requirements, models storage via `storage_plan()` (at assumed 1080p 15fps `2.0 Mbps` video + `64 kbps` audio, 2 copies, 30-day retention: `22.74 GB/day` per camera; 100 cameras = `2,274 GB/day`, `136.4 TB` stored, `263 Mbps` provisioned), and explicitly discloses that no cloud/encryption/admissibility claims are operational.

---

## 13. Key Cross-Module Workflows

1. **Standard Investigation:** `landing.py` → `evidence_upload.py` (select/create case, upload media) → `safe_upload` SHA-256 + `ingest_evidence()` → `Gatekeeper` queues 11-test examination → Run `CCTV` / `Image` / `Audio` analysis → Anchor clocks in `Settings` (manual ISO start time or cross-device `av_alignment`) → Build `Event Timeline` + `Evidence Graph` + `3D Reconstruction` → `Investigator Review` + `Custody Seal` → `Reports` PDF/CSV export.
2. **FIND → INVESTIGATE Promotion:** Upload & search CCTV in `FIND (HOME)` → Verify candidate sightings → Select *"Send to an investigation"* (`find_import.py`) → Reuses existing verified file hash (zero byte copy), logs `IMPORTED_FROM_FIND`, creates `Pending` observations, and queues INVESTIGATE examination.
3. **PROTECT → INVESTIGATE Promotion:** Monitor `RECORDED` or `LIVE` stream → Alert captured in `ALERTS & RESPONSE` → Explicitly click *"Import to Investigate"* (`import_protect_alert_to_investigate()`) → Registers snapshot/clip with SHA-256 and `IMPORTED_FROM_PROTECT` custody event under the chosen case.

---

## 14. Installation, Requirements & Application Startup

**Verified Host Environment:** Windows 11 · Python `3.11.9` · NVIDIA RTX 3050 Laptop 4 GB VRAM (`CUDA 12.6`) · 16 GB RAM.

### Setup Commands (Windows PowerShell)
```powershell
cd <project-root>
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# GPU build (skip --index-url for CPU-only execution)
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional model/tool dependencies (outside pip):
- **YOLOv8n weights:** `models/yolov8n.pt` (downloaded automatically by Ultralytics if absent).
- **OSNet Re-ID weights:** `.\.venv\Scripts\python.exe -m evaluation.download osnet` → `models/osnet_x1_0_msmt17.pth`.
- **PANNs CNN14 audio weights:** `models/Cnn14_mAP0.431.pth` + `models/audioset_class_labels_indices.csv`.
- **Whisper tiny weights:** `models/whisper_tiny/` (larger models can be placed under `models/whisper_base/`, etc.).
- **Blender 5.3.0 (required only for compiling 3D GLB scenes):** `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`.

### Verify Environment & Launch Application
```powershell
# Verify installed runtime & CUDA
.\.venv\Scripts\python.exe -c "import core.config, torch, streamlit, ultralytics; print(torch.cuda.is_available(), streamlit.__version__, ultralytics.__version__)"

# Launch TRACE-AI (opens http://localhost:8501)
.\.venv\Scripts\streamlit.exe run app.py
```

*Detailed setup, environment variables (`TRACE_AI_MAX_UPLOAD_MB`, `TRACE_AI_GPU_BATCH_SLOTS`, `TRACE_AI_GPU_WAIT_S`, `TRACE_AI_GPU_MIN_FREE_MB`), and troubleshooting:* see [`TRACE_AI_INSTALLATION_GUIDE.md`](TRACE_AI_INSTALLATION_GUIDE.md).

---

## 15. Testing & Benchmark Results

All suites use isolated temporary DBs (`tests/helpers.py`) and full-suite runs execute against an isolated workspace clone with rewritten DB paths so live data cannot be touched.

### Automated Test Runs
- **Latest full isolated regression (`final23`, `2026-12-02`, pre-cleanup fixture snapshot active):**
  - Command: `.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -t . -v` (in isolated clone)
  - Result: **Ran `708` tests — `704` passed, `0` failed, `0` errors, `4` skipped** (`tests/test_platform_expansion.py` skips requiring external Mixkit/multi-camera videos not in repo), `0` Python warnings.
- **Targeted post-edit checks (`2026-12-01` / `2026-12-02`):**
  - 8-module 3D batch (`tests.test_reconstruction_3d` + 7 related modules): **49/49 OK** (`72.348s`).
  - `tests.test_find_benchmark_v2`: **22/22 OK** (`16.542s`).
  - `tests.test_future_vision` + `tests.test_csev_future_vision` + `tests.test_m14b_review_scope_and_claims`: **29/29 OK**.
  - Adapted Playwright Chromium browser checks across all 24 routes desktop (`1440x900`) & mobile (`390x844`): **0 unhandled exceptions, 0 px horizontal overflow** (XSRF enforcement verified HTTP `204` vs `403`, PDF export verified, Three.js GLB + `3rd-Person` playback verified, Future Vision / CSEV 7 tabs + dialogs verified).

### Existing Synthetic/Benchmark Evaluation (Planned Real-World CCTV Validation Not Yet Performed)

> **Validation Status:** Every metric below reflects **Existing Synthetic/Benchmark Evaluation** on offline research datasets (`coco128`, `Market-1501`, `ESC-50`), synthetic test clips, or controlled lab edits. **Our planned real-world CCTV footage validation has not yet been performed.**

| Area & Date | Dataset / Scope | Key Measured Result | Primary Limit |
|---|---|---|---|
| **Detection (`find_v2` T2, `2026-12-01`)** | `coco128` (`126` images, `929` boxes × 5 conditions) | Original `P=0.725`, `R=0.502`; degraded `R=0.294`–`0.343`; small objects `<32px` `R=0.211` (original) / `0.056` (`blur`) | COCO train2017 overlap; general images, not CCTV |
| **FIND Query (`find_v2` T1, `2026-12-01`)** | `coco128` (`n=31` class queries, `n=33` phrasings, `n=5` negatives) | Class queries mAP `0.621`, `P@1=0.903`, `FP@10=0.71` (CLIP `ViT-B/32` mAP `0.476`); phrasings `24/33` mapped (`0` wrong substitutions); `5/5` negatives refused | Synthetic degradations; SigLIP T1 `NOT EXECUTED` |
| **Synthetic FIND Clips (`find_v1`, `2026-11-30`)** | 11 synthetic clips (`C01`–`C11`) | `ByteTrack` F1 `0.604` (`P=0.963`, `R=0.440`); `BoT-SORT` F1 `0.663`; `OC-SORT` F1 `0.607`; backlight `R=0.227` | Drawn shapes (`backpack`/`suitcase` `0%` recall) |
| **Cross-Crop Re-ID (`find_v2` T3, `2026-12-01`)** | `Market-1501` (`n=3,362` queries, 6 cams) | FIND HSV histogram `R-1=0.024` / `mAP=0.007`; CLIP `B/32` `0.094`; SigLIP `B/16` `0.203`; **OSNet-x1.0** `R-1=0.570` / `mAP=0.304` (`547.9 MB` VRAM) | People only; OSNet not integrated into FIND |
| **Tamper Lab (`2026-11-24`)** | `35` controlled variants of 5 case videos | `0/10` false alarms on originals/re-encodes; `5/5` foreign insertions; `5/5` timestamp deletions; `3/5` freezes; **`0/5` re-encoded deletions** | Blind spot on continuous-PTS deletions (`0/5`) |
| **Audio Events (`2026-11-24`)** | `ESC-50` (`40` glass break / `245` other) | `PANNs CNN14`: AP `0.971`; threshold `0.30` -> `P=1.00`, `R=0.775` | Gunshot unmeasured; acoustic rules uncalibrated |
| **3D Compile (`2026-11-27`)** | `CAM-01` (4 tracks, 101 samples, Blender 5.3) | `draft` `4.5s` (`0.26 MB`), `standard` `13.0s` (`3.5 MB`), `high` `14.1s` (`5.0 MB`); stress `60` entities `23.5s`; glTF Validator `0` errors | Uncalibrated schematic floors without site measurements |
| **PROTECT Soak (`2026-11-28`)** | 10-min synthetic stream (`17,610` frames) | `29.4`–`29.6 fps`, RSS `1,351 -> ~1,400 MB` flat, `0` dropped frames | Simulation only; physical RTSP `NOT EXECUTED` |

---

## 16. Strict Feature-Status Matrix

| Capability | Status | Verification Scope |
|---|---|---|
| Platform Hub, 24-page navigation, Case Isolation & Safe Streaming Upload | **Implemented · Integrated · Tested · Browser verified** | Unit/AppTest + Chrome Playwright (`final23` + XSRF checks) |
| Gatekeeper Lifecycle, 11-Test Video Forensics Core, Frame Examiner, Custody Seal | **Implemented · Integrated · Tested · Browser verified** | Unit + Tamper Lab (controlled) + Chrome PDF check |
| Upload Integrity Options A/B/C (`services/upload_integrity/`) | **Implemented · Integrated · Tested** | Synthetic tests (`test_evidence_upload_cctv_integrity.py`); partial P2 re-exam/store follow-ups open |
| FIND `HOME` Mode (YOLOv8n + ByteTrack, `KI-21` query guard, Worker, MotionGate) | **Implemented · Integrated · Tested · Existing Synthetic/Benchmark Evaluation** | `find_v1` + `find_v2` (`coco128`); **planned real-world CCTV footage validation not yet performed** |
| FIND `SHOP` Mode | **Inactive / Coming Soon (Gated)** | Explicit UI & service refusal |
| Evidence Graph (NetworkX + Cytoscape.js + Saved Views + Over-Time + PDF/GraphML) | **Implemented · Integrated · Tested · Browser verified** | Synthetic graph tests + browser checks; legacy `_case_protect_alerts` SQLite log notice open |
| Hybrid & Evidence-Driven 3D Reconstruction (Blender 5.3 + Three.js r128) | **Implemented · Integrated · Tested · Browser verified** | `tests.test_reconstruction_3d` (15/15) + live Three.js GLB / `3rd-Person` browser check |
| Whisper `tiny` CPU Transcription, Silero VAD Regions, Channel Analysis, AV-Sync | **Implemented · Integrated · Tested** | Synthetic speech/known-answer tests; **planned real-world CCTV footage WER validation not yet performed** |
| Speaker Diarization / MFCC Turn Similarity / PANNs Audio Events / Document Forensic Regex | **Partially implemented** | Baseline MFCC k-means unvalidated; PANNs glass-break on ESC-50 only; **no RapidOCR installed** |
| PROTECT Simulation (`RECORDED`), Camera Wall (`BoundedCameraMonitor`), Local Alerts | **Implemented · Integrated · Tested · Browser verified** | 10-min simulation soak + Chrome UI check; **notifications strictly `LOGGED_LOCAL`/`SIMULATED`** |
| PROTECT `LIVE` Multi-Camera RTSP Hardware Monitoring & Firearm Detection | **Partially implemented (`LIVE` client only) / Missing weapon model** | **Planned real-world / physical RTSP CCTV validation not yet performed**; custom weapon model absent; RTSP URL stored plaintext |
| ENF Analysis, Synthetic/Spoof Voice Screening, Automatic Face/Speaker ID, External Dispatch | **Not implemented / Prohibited (`D8` / `C2`)** | Explicitly disclosed as unavailable or blocked by standing policy |
| **TRACE-AI SENTINEL (`A1`–`A5`, `B1`–`B18`, `F1`–`F9`, `FOODBRIDGE`, `CSEV-01`–`07`)** | **Future Vision / Proposed only (UI roadmap module)** | Static UI + CSEV planning calculator verified (`29` unit tests + browser); **zero runtime code/cloud** |

---

## 17. Security, Privacy, Known Limitations & Roadmap

### Security & Responsible-Use Boundaries
- **Single-user local security model (`C1`/`C3`):** No authentication, user accounts, or role-based access control. Bind strictly to `127.0.0.1`/localhost on a trusted machine (`enableXsrfProtection = true`). Reviewer identities are self-declared text labels.
- **No encryption at rest:** SQLite databases and uploaded files reside unencrypted on local disk. Stored `protect_cameras.rtsp_url` strings remain plaintext in SQLite (masked visually on screen).
- **Epistemic & forensic boundaries:** SHA-256 proves bitstream stability from the moment of intake hashing onward, **not** pre-upload authenticity. Anomaly flags and similarity scores never prove tampering, identity, or guilt. Synthesized 3D scenes depict schematic geometry and estimated/hypothetical trajectories, never ground-truth physical certainty.

### Key Known Limitations
1. **Detection blind spots:** `yolov8n.pt` struggles on `<32 px` objects (`0.211` recall on `coco128`, `0.056` under blur) and is restricted to 80 COCO classes. Re-encoded video deletions leaving continuous timestamps (`0/5` flagged in tamper lab) remain a documented blind spot.
2. **Evidence Integrity open items (see [`TRACE_AI_NEXT_TASK.md`](TRACE_AI_NEXT_TASK.md)):** Option A (`P2`) duplicates the synchronous 11-test examination; speaker-file SHA checks can fail open in `compare_speakers`; `threat_engine.py` contains uncalled legacy functions with static scores (`protect_engine.py` uses `None`); `evidence_graph` logs missing `investigation_id` on `protect_alerts`; `1,447` historical dangling cross-DB references await owner migration approval.
3. **Environment constraints:** Only Whisper `tiny` is installed locally; `rapidocr_onnxruntime` is absent; `yolov8_weapons.pt` is absent; Streamlit buffers uploads before disk streaming.

### Roadmap & Companion Documentation
Near-term development priorities focus on closing open review items (owner-approved migrations for `protect_notifications` DDL default / RTSP credential encryption / cross-DB cleanup, real-footage scenario labelling, OSNet Re-ID evaluation for FIND, and optional OCR installation), while SENTINEL (`Stages 3–5`: Anti-Crime, CSEV, Safety, FOODBRIDGE) remains strictly gated behind validation benchmarks, privacy/legal review, and owner authorization.

**Detailed Project Documentation:**
- [`TRACE_AI_ARCHITECTURE.md`](TRACE_AI_ARCHITECTURE.md) — Module contracts, isolation rules, storage & provenance model
- [`TRACE_AI_INSTALLATION_GUIDE.md`](TRACE_AI_INSTALLATION_GUIDE.md) — Setup, models, environment variables & troubleshooting
- [`TRACE_AI_USER_GUIDE.md`](TRACE_AI_USER_GUIDE.md) — Investigator step-by-step workflows
- [`TRACE_AI_TEST_REPORT.md`](TRACE_AI_TEST_REPORT.md) & [`TRACE_AI_BENCHMARK_REPORT.md`](TRACE_AI_BENCHMARK_REPORT.md) & [`TRACE_AI_MODEL_EVALUATION.md`](TRACE_AI_MODEL_EVALUATION.md) — Exact test & benchmark records
- [`TRACE_AI_SECURITY_REPORT.md`](TRACE_AI_SECURITY_REPORT.md) & [`TRACE_AI_RELEASE_REPORT.md`](TRACE_AI_RELEASE_REPORT.md) — Security findings & readiness verdict
- [`TRACE_AI_ROXANNE_COMPARISON.md`](TRACE_AI_ROXANNE_COMPARISON.md) — Capability & ethics comparison against ROXANNE
- [`TRACE_AI_DEVELOPMENT_LEDGER.md`](TRACE_AI_DEVELOPMENT_LEDGER.md) & [`TRACE_AI_NEXT_TASK.md`](TRACE_AI_NEXT_TASK.md) — Full audit ledger & owner decision queue
