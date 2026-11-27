# TRACE-AI — AI-Powered Visual Intelligence Platform

> **"FROM FINDING WHAT WENT MISSING TO INVESTIGATING WHAT HAPPENED AND IDENTIFYING POTENTIAL THREATS IN REAL TIME."**

A comprehensive, unified visual intelligence platform integrating three major operational domains:

1. **INVESTIGATE** — Professional Crime Scene Investigation & Digital Forensics 2.0
2. **FIND** — Smart Home & Shop Object Finder (HOME & SHOP Environments)
3. **PROTECT** — Real-Time CCTV Intelligence & Emergency Alert System

---

## 🚀 Quickstart

Run the unified TRACE-AI platform:

```powershell
cd C:\CrimeInvestigationAI
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Run the complete automated test suite (**63/63 tests passing**):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

---

## 🏛️ Unified Platform Workspaces

### 1. Platform Landing Hub (`ui/pages/landing.py`)
- Initial system welcome portal with dark forensic-inspired theme.
- Direct entry cards for **INVESTIGATE**, **FIND**, and **PROTECT**.
- **Future Intelligence Preview Shelf**: *Pharmacy Intelligence*, *Medical Store Intelligence*, and *Retail Intelligence* (clearly showcased as Coming Soon previews).

### 2. INVESTIGATE Workspace
- CCTV evidence upload with cryptographic SHA-256 fingerprinting.
- YOLOv8 + ByteTrack object tracking and multi-camera association.
- Single-Video Isolated Evidence Graph (preventing cross-video contamination).
- Digital Forensics 2.0 Suite:
  - Media Authenticity & Tampering Radar (PTS/DTS continuity, compression shifts, difference heatmaps).
  - Advanced Acoustic Forensics (Mel-Spectrogram, transient impulse detection).
  - Camera Blind-Spot & Evidence Gap Analyzer.
  - Investigative Hypothesis Lab ($H_1$ vs $H_2$ stance evaluation).
  - Forensic Media Enhancement Studio (non-destructive CLAHE/Retinex, unsharp deblurring).
  - Document & Digital Artifact Forensics (EXIF extraction, regex entity parsing).
- Human-in-the-Loop review and court-grade PDF reporting.

### 3. FIND Workspace (`ui/pages/find_workspace.py`)
- Environment selector: **HOME** vs **SHOP**.
- Natural language object search (e.g. "Where were my bike keys last seen?", "Find the barcode scanner").
- Chronological Appearance Timeline with high-visibility **LAST VISIBLE APPEARANCE** callout banner.
- Dedicated, isolated FIND object graph.
- Search session history and logging.

### 4. PROTECT Workspace (`ui/pages/protect_workspace.py`)
- Live RTSP stream ingestion with masked credentials and offline simulation testing mode.
- Real-time visual intelligence: restricted-zone intrusion polygon test, late-night schedule rules.
- Real-time acoustic intelligence: impulse/shock transient detection.
- Multimodal correlation: visual intrusion + acoustic shock co-occurrence.
- Alert Centre with review workflow (`NEW`, `ACKNOWLEDGED`, `FALSE_POSITIVE`, `RESOLVED`).
- Automatic evidence snapshot capture and **1-click import into INVESTIGATE case evidence**.
- Dedicated PROTECT incident network graph.

## Workflow

1. **Evidence upload**: files are stored unmodified and fingerprinted (SHA-256) at intake,
   then validated and given a unique source ID (`CAM-01`, `PHOTO-01`, `AUDIO-01`).
2. **Settings > Evidence sources**: enter each recording's *verified* start time and
   location. This puts recordings on one clock; without it, recordings are never compared
   in time.
3. **CCTV / Audio / Image analysis**: YOLOv8n with ByteTrack, Faster-Whisper (CPU int8),
   and photo detection.
4. **Event timeline**: group tracked observations into candidate events and review them.
5. **Evidence graph** and **Incident reconstruction**: explore relationships, ask questions,
   and review cross-camera and cross-modal proposals.
6. **Investigator review**, then **Investigation reports**.

## Architecture

```
app.py                      entry point: theme + sidebar navigation
core/
  config.py                 paths, thresholds, logging (outputs/logs/app.log)
  timebase.py               when two timestamps are comparable (shared clock / anchors)
storage/
  db_manager.py             master case database, versioned additive migrations, audit trail
  sqlite_utils.py           connection helper (commit/rollback, always closes)
services/
  media/                    intake (hash, validate, register) and media utilities
  detection/                YOLOv8 + ByteTrack (fresh tracker per video)
  audio/                    Faster-Whisper transcription + time-aligned translation
  events/                   candidate event reconstruction
  correlation/              cross-camera and cross-modal proposals
  evidence_graph/           schema, engine, analysis, appearance features, rendering
  reconstruction/           question parsing, graph retrieval, 3D spec / calibration / trajectories / Blender compile
  search/                   keyword search
  reports/                  ReportLab PDF dossier
ui/
  theme.py, components.py   design system
  state.py                  session state and cached evidence graph
  pages/                    one module per navigation page
  views/                    reusable page sections
evaluation/                 metrics, benchmarks, ground truth, scenario protocol
tests/                      unittest suite with isolated temporary databases
tools/diagnostics/          standalone hardware and upload checks
```

## Evidence graph

A heterogeneous, temporal `networkx.MultiDiGraph`. It is derived from stored data on demand
and rebuilt only when the case data changes, so every edge is reproducible.

**Node types:** Camera, Location, Video Recording, Audio Recording, Image, Person Track,
Vehicle, Personal Belonging, Object, Observation, Transcript Segment, Event.

**Every relationship carries** a confidence, its reasoning (with the thresholds used), its
origin (*Evidence registry*, *Derived rule*, *AI proposal* or *Investigator*), a review
status, its clock basis (*shared-clock* or *anchored*) and the IDs of the records it was
derived from.

| Relationship | Created when |
|---|---|
| CAPTURED_BY, LOCATED_NEAR, DETECTED_IN | registry facts (file to camera, camera to location, observation to file) |
| SAME_TRACK, APPEARED_AT | ByteTrack assigned the same ID within one source |
| ASSOCIATED_WITH_EVENT | observation or track belongs to a reconstructed event |
| TEMPORALLY_OVERLAPS, APPEARED_BEFORE | event intervals overlap, or one is the nearest successor (≤300 s), **on a comparable clock** |
| CROSSED_CAMERA, POSSIBLY_SAME_OBJECT | from the association service: OSNet re-ID similarity between tracks of the same class on different cameras, checked against the camera-pair transit window; directed CROSSED_CAMERA only when the hand-off timing is comparable and feasible |
| HEARD_DURING, SUPPORTS | speech overlaps visual evidence (±5 s, comparable clock); SUPPORTS also requires the speech to name that object class |
| POSSIBLY_SAME_OBJECT | stored cross-camera or photo proposals, and investigator links |
| CONTRADICTS | location simultaneity, class mismatch, conflicting decisions, impossible transit order, event vs member review conflicts |

**Analysis:** k-hop traversal, strongest evidence path (Dijkstra on 1/confidence), Louvain
communities, betweenness/degree centrality (cameras and files excluded), wall-clock and
relative time windows, and chronological ordering.

## Evaluation

All results are measured by scripts in `evaluation/`, saved with dataset, hardware and code version under
`outputs/evaluation/`, and shown on the **Evaluation & performance** page. Nothing is estimated.

```powershell
.\.venv\Scripts\python.exe -m evaluation.download osnet market   # re-ID weights + Market-1501 (checksum-verified)
.\.venv\Scripts\python.exe -m evaluation.bench_detection         # YOLOv8n on COCO128 (auto-download)
.\.venv\Scripts\python.exe -m evaluation.bench_performance       # speed / memory on the case's videos
.\.venv\Scripts\python.exe -m evaluation.bench_reid              # cross-camera appearance matching
.\.venv\Scripts\python.exe -m evaluation.scenario                # end-to-end, needs your ground-truth labels
```

Measured on 18 Nov 2026 (RTX 3050 Laptop, 4 GB):

| Benchmark | Result |
|---|---|
| Detection, COCO128 (128 images, 929 labelled objects) | precision 0.639, recall 0.537, mAP@0.5 0.608, mAP@0.5:0.95 0.444; 8.9 ms/image |
| Processing, 4 case videos (3,008 frames) | 69 frames/s overall, 1.9–2.7× real time, 1.4 GB process RAM |
| Re-ID, Market-1501 (3,362 queries / 19,714 gallery, 6 cameras) | OSNet rank-1 57.5 %, mAP 30.9 % vs colour histogram rank-1 7.5 %, mAP 2.6 %; ImageNet ResNet-50 rank-1 10.6 % |
| Re-ID decision threshold 0.70 | precision 0.92, recall 0.56, false-match rate 1.2 % on 49,584 same / 200,000 different cross-camera pairs |
| End-to-end on case footage | **not measured yet**: requires labels, see `evaluation/SCENARIO_PROTOCOL.md` |

`evaluation/SCENARIO_PROTOCOL.md` describes how to record and label a small multi-camera scenario
(red backpack, speech, photos) so that tracking, association, graph and reconstruction metrics are measured
against your own ground truth and compared with the time+class and colour-histogram baselines.

## Digital Forensics Core (shared by FIND, INVESTIGATE and PROTECT)

Every video uploaded through **any** workspace (INVESTIGATE evidence upload, the *Forensic integrity check* page,
FIND footage, PROTECT simulation footage) is hashed with SHA-256 **before analysis** and queued for a background
examination. The interface stays responsive and shows per-video progress; results appear in the
**FORENSIC INTEGRITY CHECK** table as soon as each video finishes.

| Test | What is examined |
|---|---|
| 1 SHA-256 | hash at intake, re-hash after analysis and on demand; mismatch shown separately as *FILE INTEGRITY MISMATCH* |
| 2 Metadata | container/stream info, encoder tag, reported creation time (self-reported, not recording time) |
| 3 Frame continuity | decoded vs packet count, frozen segments **inside moving scenes** (static scenes are not flagged) |
| 4 Duplicate frames | repeated sequences of moving frames: perceptual-hash candidates confirmed at pixel level |
| 5 Timestamps | presentation gaps (in presentation order: B-frame reordering is normal), decode-order violations, duplicate PTS, VFR (info) |
| 6 Compression | keyframe cadence, encoding-regime changes; re-encoding alone is not tampering |
| 7 Tampering indicators | abrupt scene changes, splice points corroborated by other tests, inserted segments (scene resumes after a foreign segment) |
| 8 Audio | digital-silence dropouts, level steps, audio timestamp gaps, spectrogram, PANNs CNN14 sound events (unverified) |
| 9 A/V sync | stream start offset and duration mismatch (content sync not assessed) |
| 10 Media | before / at / after frames for each finding; enhancement studio works on copies only |
| 11 Coverage | missing time (timestamp gaps) and blank/obstructed view inside each recording |

**Outcomes:** *No anomaly detected* (does not prove authenticity) · *Potential tampering detected* (≥1 strong or
≥2 moderate indicators) · *High forensic concern* (strong indicators from ≥2 independent tests, a corroborated splice
or an inserted segment) · *Inconclusive* (could not be examined). Every finding states its time range, the measured
value and the threshold; no confidence scores are invented. Individual and combined batch PDF reports are generated
from the stored results.

### Validation (measured 24 Nov 2026)

Controlled tampering of 5 real recordings (`python -m evaluation.tamper_lab`, 35 files):

| Manipulation | Flagged | Notes |
|---|---|---|
| Untampered original / plain re-encode | **0 / 10** | false-alarm rate 0 % |
| 2 s of other footage inserted | 5 / 5 | all *High forensic concern*, localised to the exact seconds |
| 1.5 s deleted, timestamps kept | 5 / 5 | presentation gap localised |
| 2 s frozen frame | 3 / 5 | misses are freezes in still scenes (indistinguishable from a static camera) |
| 1.5 s copied from earlier | 2 / 5 | misses are copies of near-static material |
| 1.5 s deleted and re-encoded (continuous timestamps) | 0 / 5 | **known blind spot**: natural motion spikes in clean video (up to 174x) exceed the jump a deletion leaves (7-11x), so no safe threshold exists |

Overall detection 60 %, localisation within 1 s 72 %, false alarms 0 %. The previous heuristic engine reported
599 "anomalies" on an ordinary phone video because it compared timestamps in decode order.

Glass-breaking sounds on ESC-50 (`python -m evaluation.bench_audio_events`, 40 positives / 245 other sounds):
average precision 0.971; at the app threshold 0.30, precision 1.00 (no false alarms) and recall 0.775.
Gunshot-like detection is not measured (no labelled data available).

Long recordings (`python -m evaluation.bench_long_video`): a 5-minute 720p video (8,991 frames) is examined in
127 s (71 frames/s, about 2.4x real time) with 945 MB peak process memory; per-frame state is ~1 KB, so memory
does not grow meaningfully with length.

**Frame examiner** (Test 10, in every forensic report): extract the full-resolution frame at any time or at a
finding, then adjust brightness/contrast, local contrast, denoise, sharpen and enlarge a region (Lanczos), shown
next to the unmodified original. Saved copies are PNG files with the source and copy SHA-256 and the exact
operations, logged to the audit trail; the evidence video is only read.

## 3D incident reconstruction (Incident reconstruction → Evidence 3D reconstruction)

Builds an interactive 3D scene **only from stored evidence** and labels every element with one of
four categories:

| Category | Meaning in the scene |
|---|---|
| OBSERVED | the entity was detected in that camera at that moment; green evidence markers are the stored detections |
| ESTIMATED | computed from a detection: floor position, tracked path, uncertainty disc, camera field of view |
| INFERRED | a reasoned link (possibly the same object on two cameras), drawn as a raised dashed arc; the route is never drawn |
| HYPOTHETICAL | investigator narratives and illustrative environment presets (the "Narrative & hybrid 3D" tab) |

Pipeline: evidence → **reconstruction spec** (`services/reconstruction/scene_spec.py`, versioned JSON, the
only input to Blender) → **Blender 5.3 headless** (`scripts/blender_compile_scene.py`) → GLB → **forensic
viewer** (`ui/components_3d/forensic_viewer.py`, Three.js r128 bundled offline).

* **Presence only when observed.** Each tracked sample is shown for its own sampling interval; samples more
  than 2.5 s apart split the track and the avatar is hidden in between. Nothing is animated across a gap.
* **Dense trajectories** (`services/reconstruction/trajectory.py`): evidence records are stored once per
  sampled second, so the same detector and ByteTrack configuration are re-run over the hash-verified
  original (through the gatekeeper) and the box is stored every few frames (≤ 10 Hz). A run is used only if it
  reproduces the stored evidence (≥ 80 % of records: same track ID, IoU ≥ 0.5). On the CAM-01 recording it
  reproduced 9 / 9 records and raised the samples from 25 to 117; static objects the tracker saw (couch,
  chairs, plant) are placed as grey blocks at estimated positions with generic, labelled sizes.
* **Calibration** (`services/reconstruction/calibration.py`): ≥ 4 floor points (pixels ↔ metres) give a
  homography; positions become metric with an uncertainty radius (local metres-per-pixel × 6 px foot-point
  error, plus the calibration RMS). Points are flagged `measured` or `assumed_reference`. Uncalibrated cameras
  get a separate schematic floor (relative positions only) and say so.
* **Avatars** are neutral mannequins (MPFB body, helper geometry, hair and textures removed): they show where
  a person was, never what they looked like. Only standing and walking are depicted; the walk clip plays at
  the rate the measured floor speed needs and heading follows the measured direction of travel. No door,
  pick-up, carry or turn is synthesised.
* **Multi-camera:** one zone per camera; recordings without verified start times are labelled *NOT
  SYNCHRONISED* and keep their own clocks. Associations whose recordings are no longer in the case are
  ignored and counted.
* **Viewer:** orbit / pan / zoom, Blender camera viewpoints, follow, play / pause / seek / frame step,
  0.25–4× speed, event list with previous / next, observed intervals under the scrubber, layer and category
  toggles, click-to-inspect provenance from glTF extras, and the original keyframe (with its box) beside the
  3D view, synchronised to the playhead.
* **Caching:** a GLB is reused only when the spec hash and the compiler-script hash both match.
  The legacy `compile_reconstruction_to_glb(recon_id, scene_type, events)` still works (via `spec_from_events`).

Measured 27 Nov 2026 on the CAM-01 recording (4 tracks, 101 samples; AMD Ryzen 7 170 + RTX 3050 Laptop 4 GB, 16 GB RAM),
`python -m evaluation.bench_reconstruction_3d d1b5c159282f`:

| Quality | Avatars | Compile (wall) | Blender peak RAM | GLB | Triangles |
|---|---|---|---|---|---|
| draft | proxies only | 4.5 s | 261 MB | 0.26 MB | 1.2 k |
| standard | ≤ 6 rigged, body LOD 50 % | 13.0 s | 403 MB | 3.5 MB | 84 k |
| high | ≤ 12 rigged, full mesh | 14.1 s | 420 MB | 5.0 MB | 137 k |

Stress test (CAM-01 tracks duplicated to 60 entities, 1,515 samples — load test, not evidence): 23.5 s in
Blender, 6.5 MB GLB (the previous compiler timed out at 120 s on the real case's 114 entities). Viewer in
headless Chrome on the RTX 3050 while playing: 143 fps (44 draw calls) for CAM-01, 138 fps (392 draw calls)
for the stress scene. Khronos glTF Validator: 0 errors (16 `NODE_SKINNED_MESH_NON_ROOT` warnings, the
standard Blender armature hierarchy). Captures: `outputs/evaluation/reconstruction_3d_captures/`.

Limitations: CAM-01 has no site measurements, so it is shown on a schematic (non-metric) floor and the generic
couch block overlaps the avatar beside it; ByteTrack re-identifies the same person under new IDs after
occlusion, and these tracks are not merged automatically; only stand / walk poses exist (a crouching person is
shown standing); headless Chrome frame rates are capped near the display rate, so they show headroom, not a limit.

## Database and migration

Existing case databases upgrade automatically on first start. The migrations are additive:

* v2 adds `recorded_start`, `location`, `processing_status` and `processed_at` to
  `evidence_sources`, and imports camera time anchors from `outputs/cross_camera_links.db`
  (the old table is left in place).
* v3 adds indexes for relationships and review status.
* v4 adds track embeddings, cross-camera associations, camera transit windows and ground-truth label tables.
* v5 merges duplicate detections left by earlier re-runs (a timestamped backup is written to `database/backups/` first).
* v6–v13 add the TRACE-AI 2.0 forensics pages and the FIND / PROTECT workspaces.
* v14 adds the Digital Forensics Core tables (examinations, per-test results, timestamped findings).
* v15–v16 add image forensics, hybrid 3D sessions, the evidence gatekeeper and durable jobs.
* v17 adds `camera_calibration` (ground-plane homographies); v18 adds `trajectory_runs` and `track_points` (dense tracker output).

Back up `database/` and `outputs/*.db` before upgrading if the case matters.

## Hardware notes (RTX 3050 Laptop, 4 GB VRAM)

YOLO runs on CUDA when available, otherwise on the CPU. Whisper always runs on the CPU (int8),
so VRAM stays free for detection. Detection crops, thumbnails and H.264 conversions are
cached, and the evidence graph is rebuilt only when the data fingerprint changes.

## Known limitations

* Colour is estimated from crop pixels (HSV bins) and is lighting-dependent.
  Keyframes recorded before this version have boxes drawn on them; the crop is inset to
  reduce that effect.
* Question answering uses a curated vocabulary (object aliases, colours, cameras, times),
  not a neural language model.
* Cross-camera matching uses an OSNet re-ID model trained on people (MSMT17). Its accuracy is measured on
  Market-1501, not on your cameras; it is not validated for bags or vehicles, which are always sent to review.
* End-to-end accuracy on your own footage is only measured once you label it (see the protocol below).
* Photographs carry no verified capture time and are therefore not placed on the timeline.
