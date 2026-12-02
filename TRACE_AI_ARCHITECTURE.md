# TRACE-AI architecture

TRACE-AI is a single-user, local investigative decision-support application (Streamlit, Python
3.11, SQLite) for CCTV, image and audio evidence. It never decides identity, guilt or intent:
every AI output is a lead for an investigator to review against the original evidence.

This document describes the code as it is on 2026-12-02 (HEAD `4a130c5` plus working-tree updates;
see `TRACE_AI_DEVELOPMENT_LEDGER.md`). Status words follow the ledger's register.

## 1. Interfaces

| Interface | Pages (`ui/pages/`) | Purpose |
|---|---|---|
| FIND | `find_workspace` | Search recorded CCTV for an object class (YOLOv8n + ByteTrack), HOME environment. SHOP is gated "Coming Soon". |
| INVESTIGATE | `evidence_upload`, `dashboard`, `workstation`, `forensic_integrity`, `acoustic_forensics`, `coverage_analysis`, `hypothesis_lab`, `enhancement_studio`, `document_forensics`, `cctv_analysis`, `audio_analysis`, `image_evidence`, `repository`, `evidence_graph`, `event_timeline`, `incident_reconstruction`, `review`, `reports` | Case-scoped evidence intake, upload integrity checks (Options A/B/C), forensics, analysis, graph, 3D reconstruction, review and reporting |
| PROTECT | `protect_workspace` (delegating to `ui/views/protect/*`) | Live RTSP client or simulated recording monitoring: camera wall (`BoundedCameraMonitor`), zones, rules, local-only alerts, alert import into a case |
| Future Vision | `future_vision` (backed by `ui/future_vision/*`) | Static roadmap & architecture UI (`TRACE-AI SENTINEL`: `ANTI-CRIME`, `SAFETY`, `FOODBRIDGE`, `CSEV`, `ADVANCED`, `SHARED`). Reads/writes zero data; no operational code |
| Admin / Hub | `landing`, `evaluation`, `settings` | Hub portal, benchmarks, system and GPU status |

Note: `ui/pages/media_authenticity.py` exists on disk as an unregistered legacy orphan module outside `st.navigation`.

`app.py` builds the navigation (`st.navigation`, 24 pages across 12 groups), runs `db_manager.init_database()` once at
start-up, and draws the case context before and after each page.

## 2. Investigation scoping

The selected investigation lives in `st.session_state["active_investigation_id"]`.
`ui.state.active_investigation_id()` returns it only if the investigation exists. `ui/case_scope.py`
is the single definition of what a case owns: sources, observations, events, hybrid
reconstructions, examinations (through their source), audit entries attributable to the case's
records, and per-case form drafts. Every function fails closed: an empty or unknown case returns
nothing.

Write paths check ownership as well:
- `register_upload` requires a valid case; a duplicate from another case reveals nothing.
- `save_hybrid_reconstruction` refuses saves without a case or citing another case's evidence.
- `record_graph_relationship` and the correlation review functions refuse cross-case links.
- The PROTECT alert import requires a case and never moves a record between cases.
- Hypotheses and document artifacts are created and evaluated only within their case.

## 3. Evidence lifecycle

1. **Intake** (`services/media/intake.py`, `safe_upload.py`): chunked read, SHA-256 computed
   while writing, temporary `.tracepart` file, `fsync`, atomic `os.replace`, size limit
   (`TRACE_AI_MAX_UPLOAD_MB`), never overwrites. Rejected files go unchanged to
   `outputs/quarantine/<date>/` with a `.rejection.json` record.
2. **Gatekeeper** (`services/gatekeeper/gatekeeper.py`): lifecycle states UPLOADED → REGISTERED →
   VALIDATING → EXAMINING → REVIEW_REQUIRED / CLEARED_FOR_PROCESSING → PROCESSING → PROCESSED,
   with FAILED, QUARANTINED and CANCELLED. Leaving quarantine requires re-validation.
   `authorize_operation` checks case scope, state, file and hash before analysis.
3. **Forensic examination** (`services/forensics/examination.py`, `services/upload_integrity/`): 11 video tests in a background
   worker with an immutable `WorkerExecutionContext` and thread-scoped database routing
   (`db_manager.scoped_master_db`, fail-closed), plus three separate Upload Integrity workflows (`Options A/B/C`:
   Atom-like 7-protocol workflow, PyAV Standard Export Check, and 3-mode Advanced Source Integrity). A hash mismatch
   quarantines the source. `unified_orchestrator` maps test status via structured severity counts (`CONTROLLED_STATUSES`).
4. **Chain of custody & custody seals**: `chain_of_custody_events`, `audit_logs`, `preserved_review_history` are plain
   SQLite tables. `services/forensics/custody_seal.py` appends a verifiable `sha256-chain-v1` `.jsonl` seal file under
   `outputs/custody_seals/<case>.jsonl` (printed in PDF reports). It is not a cryptographic third-party signature.

## 4. Analysis services (`services/`)

| Area | Modules | Notes |
|---|---|---|
| Detection and tracking | `detection/yolo_detector.py`, `find/finder_engine.py` | YOLOv8n (COCO classes only), ByteTrack with a fresh model per run |
| GPU sharing | `gpu_coordinator.py` | Batch GPU jobs share `TRACE_AI_GPU_BATCH_SLOTS` (default 1); waits time out to the CPU; low free memory selects the CPU; CCTV analysis retries on the CPU after a CUDA out-of-memory error |
| FIND jobs | `find/finder_engine.py` | Single worker, immutable `FindExecutionContext`, state machine QUEUED/RUNNING/CANCELLING → terminal, duplicate rejection, cooperative cancel, bounded job memory, GPU slot via `gpu_coordinator`. A status file per job (`outputs/find_jobs/`) survives restarts; a job whose server stopped first is reported as INTERRUPTED |
| Forensics | `forensics/` (examination, image, document, enhancement, coverage, hypothesis lab, authenticity [older engine, page not in navigation]) | Indicators, not proof |
| Audio | `audio/{whisper_transcriber,batch_transcription,speech_regions,channel_analysis,call_analysis,speaker_segments,conversation_intel,transcript_mentions,transcript_topics,av_alignment,acoustic_forensics}.py`, `forensics/{panns,audio_examination}.py` | Faster-Whisper CPU `int8` (installed: `tiny` only), Silero VAD regions + LID, planar stereo diagnostics, rule-based acoustic transients (no confidence), PANNs CNN14 on CPU, baseline MFCC turns (unvalidated), cross-device sound sync, read-only audio integrity exam (`ENF` unimplemented, spoofing unexamined) |
| Correlation | `correlation/` (track association with OSNet re-ID, cross-camera event links, cross-modal links) | All proposals need review; cross-case pairs refused |
| Events | `events/{event_reconstruction,timeline_sources}.py` | Candidate events per source and multi-clock timeline aggregation (`SHARED_CLOCK`, `ANCHORED`, unverified pass clock) |
| Evidence graph | `evidence_graph/` (engine, schema, analysis, workspaces, vocabulary, visualization) | NetworkX MultiDiGraph (18 nodes, 24 relations) built per case across 4 DBs; Louvain communities, betweenness/degree/closeness, review-only link proposals, isolated evidence, versioned saved views, Over-Time bins; Cytoscape.js default + PyVis legacy; HTML/GraphML/CSV export |
| 3D reconstruction | `reconstruction/` (scene_spec v2, calibration, trajectory, blender_scene_compiler, reconstruction_registry, spec_compare, hybrid narrative/voice path, query_engine) | Spec → headless Blender 5.3 (measured walk/run cycles, `z=0` floor contact, NLA blends, narrative props) → GLB → Three.js r128 viewers (`forensic_viewer`, `detroit_viewer`); classes OBSERVED/ESTIMATED/INFERRED/HYPOTHETICAL |
| PROTECT | `protect/` (protect_engine, live_monitor `BoundedCameraMonitor`, threat_engine, weapon_detector) | Notifications strictly `LOGGED_LOCAL`/`SIMULATED`; acoustic impulse alerts in simulation; physical RTSP hardware `NOT EXECUTED`; custom weapons model not installed |
| Reports & Evidence Library | `reports/report_generator.py`, `forensics/report.py`, `services/evidence_library.py` | ReportLab PDFs; unified read-only file identity inventory; audit section limited to case-attributable entries |

## 5. Storage

Four SQLite WAL files: `database/investigation_master.db` (schema v19, 50 active tables; gated M20 `case_camera_transitions` behind `TRACE_AI_ENABLE_MIGRATION_20=1`),
`outputs/event_reconstruction.db`, `outputs/cross_camera_links.db` and
`outputs/evidence_graph_relationships.db`, plus `storage/{backup_and_integrity,cross_db_integrity}.py`. Connections use WAL, foreign keys, commit/rollback.
Migrations are additive and run only through `init_database()`. Demo fixtures (`INV-2026-HQ-0941`, `CAM-LIVE-01..03`) are gated behind `TRACE_AI_SEED_DEMO_FIXTURES=1`. Derived files (keyframes,
annotated videos, forensic outputs, word timings, Blender scenes, custody seals, reports) live under
`outputs/`. Paths are configurable through `TRACE_AI_*` environment variables (used by the
test isolation).

## 6. Testing architecture

`tests/helpers.TempDatabaseCase` redirects all four databases and every upload and output folder
to a temporary directory. `tests/fixtures/legacy_live_snapshot/` supplies pre-cleanup SQLite backup snapshots for legacy suites (`test_platform_expansion`, `test_trace_ai_2_0`). AppTest drives the real pages. The full suite runs in an isolated clone
with copied data and every stored path rewritten into the clone, so a failure in
isolation cannot reach live data (`final23`: 708 run, 704 passed, 4 skipped).

## 7. Standing constraints

From `AGENTS.md` (D1-D8, C1-C7): no facial recognition, no automatic person identification, no
guilt labelling, no fabricated evidence or scores; original pixels are OBSERVED and model output
is ESTIMATED; approval never changes the epistemic class; PROTECT notifications are local only;
no login (a self-declared reviewer name is never presented as authenticated); no commits without
authorization.
