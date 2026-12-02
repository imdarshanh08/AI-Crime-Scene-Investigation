# TRACE-AI Development Ledger and Master Pending Work Register

Single running record of what has been verified, changed and is still pending under the master
completion directive (received 2026-11-28). Every status below was checked against the code or a
test run on the date shown; nothing is marked complete because a UI element exists.

Status vocabulary: **COMPLETE AND VERIFIED** · **IMPLEMENTED, NOT FULLY VERIFIED** · **PARTIAL** ·
**NOT IMPLEMENTED** · **BLOCKED** (needs a decision, data or hardware) · **NOT APPLICABLE**.

---

## 1. Verified baseline (Milestone 0, 2026-11-28)

| Item | Value | How checked |
|---|---|---|
| Branch / HEAD | `main` / `4a130c56ef914dd6e41f200996964e9562a9796a` (matches the historical value) | `git rev-parse` |
| Working tree | 97 status entries before this session's edits (matches the historical count) | `git status --short` |
| Master DB SHA-256 | `3acd460adba8b7aface7881eb3380bb902c90f44aa282ef05cb555e315168a1e` (matches the historical value) | `sha256sum`; WAL empty |
| Master DB | schema 19, 51 tables, `PRAGMA integrity_check` ok | read-only (`mode=ro&immutable=1`) |
| Audit entry `log_id=1975` | present and unchanged: "Forensic examination failed … FOREIGN KEY constraint failed", 2026-11-28 11:39:03 | read-only query |
| Auxiliary DBs | event_reconstruction 804 rows, cross_camera_links 2, evidence_graph_relationships 249 | read-only fingerprint |
| Runtime | Python 3.11.9; torch 2.11.0+cu126 (CUDA 12.6, RTX 3050 Laptop GPU available); torchvision 0.26.0; torchaudio 2.11.0; ultralytics 8.4.203; streamlit 1.67.0; opencv-python 5.0.0.93; faster-whisper 1.2.1; ctranslate2 4.8.5; networkx 3.6.1; pyvis 0.3.2; av 18.1.0; numpy 2.4.6; pandas 3.1.1; reportlab 5.1.0; pillow 13.0.0; psutil 7.2.2; onnxruntime 1.31.1 | `importlib.metadata` |
| Not installed | scipy, scikit-learn, librosa, spacy, transformers, sentence-transformers, pyannote.audio, speechbrain, faiss-cpu, open-clip-torch, torchreid, panns-inference (PANNs CNN14 runs from the project's own module) | same |
| Full test suite (before this session's edits) | **297 tests, OK, 4 skipped** (skips: test videos not on disk in `test_platform_expansion`) | clone of the tree with copied data, all stored paths rewritten into the clone, `unittest discover` |
| Streamlit server | not running (nothing listening on 8501-8510); not started | `Get-NetTCPConnection` |

Rules followed throughout: no commits or pushes (standing decisions D4/D5), no destructive Git
commands, no migrations, no changes to real evidence, outputs, backups or database records. Tests
run only on temporary databases inside scratch clones. Each edited file is backed up first in a
git-ignored `backup_*` folder with a SHA-256 manifest.

### Recent history this ledger inherits
- **Phase 3C.2 / 3C.2.1 / 3C.2.2 (Claude Code, 2026-11-27).** Investigation isolation. The
  read-only audit found cross-case leaks and wrong-case writes in Evidence Upload, Forensic
  Integrity, Reports, Incident Reconstruction, Dashboard and the correlation tabs. Remediation
  added `ui/case_scope.py` and write-side guards, with regression tests in
  `tests/test_phase3c22_isolation.py` (43 of the first 45 failed against the old code; the file
  was later extended, including by the other agent). Backups: `backup_phase3c2_remediation_20261127_145147/`,
  `backup_phase3c22_20261127_152819/`. That phase's final report was not delivered before the
  session ended; its tests pass in the 297-test baseline above.
- **Another agent, 2026-11-27 17:10 to 2026-11-28 15:25** (backups `backup_phase3c23_*`,
  `backup_p0_*` … `backup_p2_2_2_*`, `backups/phase*_20261128`). Phase 3C.2.3 isolation, event
  ownership and access control, cross-camera scope and review atomicity, PROTECT simulation
  model, gatekeeper upload compatibility, the asynchronous worker DB isolation that followed the
  `log_id=1975` incident (`WorkerExecutionContext`, `scoped_master_db()`, fail-closed routing),
  and FIND Stage A/B. It left no written ledger; this document reconstructs its work from code,
  tests and backups.
- **Real-data change outside the test runs.** On 2026-11-27 between 16:03 and 16:05 the real
  master DB gained migration 19 (`preserved_review_history`, empty) and one FIND HOME upload and
  search, with four audit rows. The video file is named
  `mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4`. A read-only comparison
  showed that only rows were appended; no existing row was altered. This ledger's author did not
  make that change.
- **Stray folder `<REPO_ROOT>\sandbox\`.** Created by mistake by the Phase 3C.2.1
  audit tooling. It holds 175 files, each byte-identical to a project source or fixture file;
  the manifest is in the scratchpad (`p3c22/stray_sandbox_manifest.sha256`). It has been
  unchanged at every check since, including 2026-11-28. **Deletion awaits the user's
  authorization.** The tooling now writes only to the scratchpad.

---

## 2. Decisions needed before some work can start

These requirements in the master directive conflict with standing decisions in `AGENTS.md`, or
need a ruling. They are marked BLOCKED and will not be implemented without an explicit decision.

| # | Requirement | Conflict | Proposal |
|---|---|---|---|
| Q1 | Authorized face matching (3.4) | D8: no facial recognition | Keep blocked. Offer scene matching instead (Q-free). |
| Q2 | Speaker identification, voiceprints, voiceprint comparison (3.1, 3.3) | D8: no automatic person identification | Allow anonymous diarization (SPK-1, SPK-2 per recording, like ByteTrack IDs). Comparing against authorized reference samples needs a written decision: who authorizes, how consent and results are labelled, and what thresholds are measured. |
| Q3 | Accent analysis (3.1) | Infers a sensitive personal attribute; not covered by D1-D8 | Keep blocked unless explicitly approved. |
| Q4 | Text authorship attribution (3.2) | D8 (identifies a person) and unvalidated science | Keep blocked. |
| Q5 | Reconstruction classes OBSERVED / INFERRED / HYPOTHETICAL / INVESTIGATOR_PROVIDED / UNKNOWN (5.4) | D7/C4 fix four classes: OBSERVED, ESTIMATED, INFERRED, HYPOTHETICAL | Keep C4 as the epistemic class. Record "investigator-provided" as the *source type* (TEXT/VOICE are already stored) and "unknown" as missing provenance, not as new classes. |
| Q6 | Gatekeeper states RECEIVED … FAILED (2.2 B) | Existing 11-state model with tested transitions | Keep the existing names; publish a mapping (see 3.2). Renaming states would touch every caller and migration 16. |
| Q7 | "Preserve original files even when validation fails" (2.2 B) | RESOLVED 2026-11-28 (the master directive requires it) | Rejected uploads are kept unchanged in `outputs/quarantine/<date>/`, with a `.rejection.json` record and an audit entry |
| Q8 | Commits | D4/D5: no commits or pushes without authorization | Nothing is committed. Say if commits should start. |
| Q9 | Deleting `sandbox/` | Earlier instruction: no deletion without authorization | Waiting. |
| Q11 | Turning XSRF protection back on | RESOLVED 2026-11-29: approved by the owner, verified in a browser, enabled (see SEC-XSRF) | — |
| Q12 | Nullable confidence for document artifacts | `document_artifacts.confidence` is `NOT NULL`; there is no OCR model, so there is no confidence | Additive migration making it nullable (needs approval). Until then 0.0 is stored with `confidence_status: NOT_APPLICABLE` in the metadata. |
| Q10 | Heavy new models (CLIP/open-vocabulary detectors, pyannote, spaCy/transformer NER) | Directive requires benchmarks first; 4 GB VRAM | Evaluate one at a time on CPU or a quantised build, on labelled data, before adding to `requirements.txt`. |

---

## 3. Master pending work register

Columns: requirement · status · what exists (files) · missing work / next action · tests.
"KI-n" refers to `.claude/skills/trace-ai-system-architect/references/known-issues.md`;
"DEF-x" refers to `CONSOLIDATED_DEFECT_REGISTER_AND_PLAN.md`.

### 3.1 FIND

| ID | Requirement | Status | Exists | Missing / next action | Tests |
|---|---|---|---|---|---|
| FND-UP | CCTV video upload | COMPLETE AND VERIFIED (2026-11-28) | `finder_engine.save_uploaded_find_video` → `services/media/safe_upload.py` | — | `test_m1_m2_*`, `test_p2_2_gatekeeper_upload_compatibility` |
| FND-REF | Reference-image upload | COMPLETE AND VERIFIED | `save_uploaded_reference_image` (now chunked, atomic) | — | `test_m1_m2_*` |
| FND-DET | YOLOv8 detection, ByteTrack tracking, fresh model per search | IMPLEMENTED, NOT FULLY VERIFIED | `finder_engine.search_object_in_video` | Accuracy only on synthetic data; needs labelled footage (FND-BENCH) | `test_phase3a_find_reliability` 01-03 (fake model) |
| FND-MAP | COCO validation, exact mapping, opt-in proxies, KI-21 fix | COMPLETE AND VERIFIED | `EXACT_QUERY_CLASSES`, `classify_query_mapping` | — | `test_phase3a` 04, 06 |
| FND-KF | Timestamps, crops, track-aware keyframes, final-sighting preservation, crop-name safety | COMPLETE AND VERIFIED | `finder_engine` | — | `test_phase3a` 07, 08 |
| FND-SIM | Similarity-based candidates | PARTIAL | HSV colour histogram only | Semantic matching needs an embedding model (FND-CLIP) | `test_phase3a` 03 |
| FND-GRF | FIND → Evidence Graph | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | FIND's own graph (`build_find_evidence_graph`, now with `POSSIBLY_CONTINUES` links). **New: FIND → INVESTIGATE import** (`services/find/find_import.py`, FIND page "Send to an investigation"): the footage is registered in the chosen case with the same hash-derived source ID that Evidence Upload would give it (one identity for the same bytes), referenced in place and not copied. Its SHA-256 must equal FIND's intake examination hash when there is one. Each sighting becomes a Pending observation with stored values only. A custody event `IMPORTED_FROM_FIND`, an audit entry and an INVESTIGATE examination follow. A file held by another case is refused without naming it; re-import is idempotent; a later upload of the same file is recognised as the same evidence. From there the sightings are in the case graph like any observation. `tests/test_find_import.py` (5 tests); with the FIND, intake and identity suites: 54 OK. Backup `backup_find_import_20261129_101449`. | `test_find_import` |
| FND-INT | Forensic integrity gate before search | COMPLETE AND VERIFIED | `validate_footage_integrity`, `IntegrityBlockedError`, exam queued on upload | — | `test_phase3a`, `test_p2_2` |
| FND-A1 | Background worker, immutable context, thread-safe registry, duplicate rejection | COMPLETE AND VERIFIED | Stage A: `FindExecutionContext`, `_FIND_EXECUTOR` (1 worker), `_FIND_LOCK`, `DuplicateFindJobError` | — | `test_phase3a` 09, 10 |
| FND-A2 | Progress, cancellation, partial evidence, error handling, teardown | COMPLETE AND VERIFIED (2026-11-28) | Stage B state machine, `cancel_find_search`, `get_find_job_progress`, `drain()` | **Fixed this session:** a cancel arriving after an unsupported-class result turned the job into FAILED with an internal error; a late cancel after completion bypassed the state table without trace. Finished jobs now have a memory bound of 100. | `test_phase3a` 11-14; `test_m1_m2_*` (4) |
| FND-A3 | Job status survives a server restart | COMPLETE AND VERIFIED (2026-11-28) | Each FIND job writes a status file `<outputs>/find_jobs/<search_id>.json` (atomic replace; status, stage, counts, times, error; the server's PID and process start time; no results) at submission, start, cancel, failure and finish. `list_find_job_history()` reports a job left QUEUED/RUNNING/CANCELLING by a server process that is no longer running as the new terminal state `INTERRUPTED`, and updates its file. A reused PID is recognised by its start time. Files are never deleted. No database migration. The FIND page shows a "Search history" expander (open when something was interrupted). `tests/test_m15_find_job_records.py`, 4 tests, including a real restart: a child process starts a search and exits abruptly while it is RUNNING; the test process then reports it INTERRUPTED. All 4 error on the old engine (new function). Backup `backup_m15_find_records_20261128_223008`. | — |
| FND-B | Streaming upload: chunks, incremental SHA-256, temp file, size limit, atomic rename, interrupted-upload cleanup, Windows-safe, gatekeeper compatible | COMPLETE AND VERIFIED (2026-11-28), with one limit | `safe_upload.stream_upload_to_disk`: 1 MiB chunks, `.tracepart` + `fsync` + `os.replace`, `TRACE_AI_MAX_UPLOAD_MB` (default 2048), never overwrites, sweeps only its own stale temp files, gatekeeper re-hash must match | **Limit:** `st.file_uploader` holds the whole upload in memory before this code runs; measured peak Python allocation stays under half the file size, but the old code did not copy either (CPython's `BytesIO` shares its buffer), so this is not a memory saving. True browser-to-disk streaming would need a different upload endpoint. | `test_m1_m2_*` (9) |
| FND-B2 | Same guarantees for INVESTIGATE intake and PROTECT simulation uploads | COMPLETE AND VERIFIED (2026-11-28) | `media_processor.save_uploaded_stream`, `protect_engine.save_uploaded_sim_video` | **Fixed defect:** intake reused any file already under the hash-derived name. A partial file from an interrupted write was registered with a SHA-256 that its contents did not match. | `test_m1_m2_*` |
| FND-C | Shared GPU coordination, controlled model loading, OOM handling, CPU fallback | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28) | `services/gpu_coordinator.py`. Batch GPU jobs (CCTV analysis, FIND search, dense trajectories) share `TRACE_AI_GPU_BATCH_SLOTS` (default 1). A job waits up to `TRACE_AI_GPU_WAIT_S` (120 s), then runs on the CPU and says why. Below `TRACE_AI_GPU_MIN_FREE_MB` (400) free memory, every caller (including PROTECT) uses the CPU. CCTV analysis that runs out of GPU memory is repeated from the start on the CPU. A FIND search that runs out fails with a plain message. Settings shows active jobs and recent fallbacks. | Not covered: OSNet re-ID picks its device once, at first load; PROTECT real-time never waits for a slot. VRAM per model is not yet measured on the RTX 3050. | `test_m3_gpu_coordinator` (10). Concurrency probe: old code ran 2 GPU jobs at once, new code at most 1 **2026-11-28, real-exception check:** asking CUDA for twice the card's memory (about 8 GB on the 4 GB RTX 3050, driver 621.40) did *not* fail. The Windows driver spilled it into shared system memory, so on this machine a true CUDA out-of-memory error may never be raised. The free-memory threshold (`TRACE_AI_GPU_MIN_FREE_MB`) is the effective guard, and the remaining risk is a large slowdown rather than a crash. The OOM path was then exercised with a real `torch.OutOfMemoryError` raised by PyTorch's allocator under a per-process memory cap: it is recognised, the job is repeated on the CPU and no GPU memory stays held (`tests/test_m3b_real_cuda_oom.py`, 2 tests; skipped without CUDA). Before the cap was used, the first version of that test left its 8 GB block cached and made the next GPU test fall back to the CPU; the test now empties the cache and removes the cap. |
| FND-CLIP | Open-vocabulary detection, CLIP-style embeddings, reference-image semantic matching | NOT IMPLEMENTED | No packages installed | Evaluate a small model (for example YOLO-World-s or an open-CLIP ViT-B/32) against the COCO baseline on labelled clips; VRAM budget 4 GB | — |
| FND-FAISS | Vector retrieval | NOT IMPLEMENTED | — | Only justified once embeddings exist and collections are large; NumPy search is enough below ~100k vectors | — |
| FND-REID | Object re-identification and cross-camera tracking in FIND | PARTIAL | OSNet re-ID exists for INVESTIGATE track associations (`services/correlation/reid.py`, 92% precision at ≥ 0.70 on Market-1501 people) | Not used by FIND; other classes are not validated | `test_association` |
| FND-OCC | Occlusion handling, track continuity | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | New `services/find/track_continuity.py`: from stored sightings, links track fragments of the same class when the next one starts after the previous ended, within 3 s, and its first box centre is within 0.75 box diagonals of the previous last box. Overlapping fragments are never linked; each fragment gets at most one successor and one predecessor (closest in time, then space). Links are ESTIMATED continuity candidates, never identity. Integrated: FIND results page "Possible track continuations" table (works for past searches; no migration) and `POSSIBLY_CONTINUES` edges in the FIND graph. Limitation: thresholds are not tuned on labelled footage (ID switches not measured, FND-BENCH). `tests/test_fnd_occ_track_continuity.py` (5 tests, including the page render); with `test_phase3a_*` and `test_m15_*`: 23 OK. Backup `backup_fnd_occ_20261129_094006`. | `test_fnd_occ_*` |
| FND-LONG | Long recordings (10/30/60 min) | PARTIAL; efficiency IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | New `services/find/motion_gate.py`: opt-in motion gating. A sampled frame is analysed only when its 64x36 grey thumbnail differs from the last analysed frame by at least 2 grey levels, or when 1 s has passed (a periodic keyframe, so stationary objects are still found). Never used with continuous tracking. Wired through `search_object_in_video`, `FindExecutionContext`, `submit_find_search` and the FIND page checkbox (off by default, with the trade-off in its help); the status message and result report skipped frames. Real footage (stored 5-minute 720p looped clip, query "person", every 5th frame, GPU): gating off 86.8 s, 1799 frames analysed, 666 sightings, first seen 2.17 s, last seen 299.97 s; gating on 34.1 s (2.5x faster), 738 analysed, 1061 unchanged frames skipped, 368 sightings, first seen 2.34 s, last seen 299.97 s. The clip's SHA-256 is unchanged; temporary databases were used. Limit: a small object that appears and disappears within 1 s can be missed; fewer sightings are recorded. 10/30/60-minute footage still unavailable. `tests/test_fnd_long_motion_gate.py` (5 tests: every moving frame analysed, about 1 frame per second when static, slow drift adds up, off with continuous tracking, option reaches the job). Backup `backup_fnd_long_20261129_094340`. | `test_fnd_long_*`, `evaluation/bench_long_video.py` |
| FND-ENV | Home, Shop, College, Office, configurable environments | PARTIAL | HOME active; SHOP gated as Coming Soon (standing decision) | College/Office need a requirement brief like SHOP; an environment registry would replace the HOME/SHOP branches | `test_phase3a` 05 |
| FND-BENCH | Precision, recall, F1 on labelled footage | PARTIAL | `evaluation/` scenario and detection benchmarks exist | Ground truth for FIND queries is missing; earlier scenario labels were entered by a scratch script and must be re-labelled before they count | `test_scenario_evaluation` |

### 3.2 INVESTIGATE: Digital Forensics 2.0 and Gatekeeper

| ID | Requirement | Status | Exists | Missing / next action | Tests |
|---|---|---|---|---|---|
| DF-INT | SHA-256 at intake, re-verification, originals preserved, metadata, format/codec validation | COMPLETE AND VERIFIED | `intake.register_upload`, `gatekeeper.validate_evidence_file`, exam T01/T02 | — | `test_forensics_core`, `test_phase3b_*`, `test_m1_m2_*` |
| DF-VID | Video tests: container/codec, metadata, timestamps, continuity, duplicates, compression, combined indicators, A/V sync, review frames, coverage | IMPLEMENTED, NOT FULLY VERIFIED | `services/forensics/examination.py` (11 tests), background worker with `WorkerExecutionContext` | Detection evidence: `evaluation.tamper_lab` 2026-11-24 gave 0/10 false alarms, 60% overall detection and 0/5 for re-encoded deletions; re-run and publish in the benchmark report | `test_forensics_core`, `test_p2_2_2_async_worker_db_isolation` |
| DF-IMG | EXIF, metadata consistency, compression, ELA, noise maps, dimensions | IMPLEMENTED, NOT FULLY VERIFIED | `services/forensics/image_forensics.py` | ELA and noise maps are screening indicators; no measured false-positive rate | `test_forensics_2_0_and_3d` |
| DF-AUD | Audio metadata, sample rate, clipping, silence, discontinuities, waveform, mel-spectrogram, sound events, integrity indicators | IMPLEMENTED, NOT FULLY VERIFIED | `services/audio/acoustic_forensics.py`, `services/forensics/audio_tests.py` (PANNs CNN14 on CPU, scores labelled unverified) | Re-check DEF-EI-04 (fixed confidence for an ambient-noise event) after the 2026-11-27 changes | `test_forensics_2_0_and_3d`, `test_phase2_evidence_integrity` |
| DF-COC | Chain of custody: intake, hashes, processing history, audit ledger, review status, derived artefacts, export history | PARTIAL; tamper evidence IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | New `services/forensics/custody_seal.py`: a seal is a SHA-256 hash chain over the case's `chain_of_custody_events` in insertion order, plus the hash of the previous seal, appended to `<outputs>/custody_seals/<case>.jsonl` (append only; no schema change) and audited. Verification recomputes every seal: an edited, deleted or reordered sealed event, or an edited seal file, shows as ALTERED; later events are counted as not yet sealed. Integrated: the Forensic integrity custody tab now lists the custody events themselves (it did not before), the seal status and a "Seal the custody record now" button. PDF report section 2 prints the seal status and chain hash, so exported reports keep an outside copy. Limits: not a signature; whoever can rewrite both the database and the seal file can forge a pair (stated in the UI and PDF). Export history still covers PDF only, and `audit_logs` still has no case column (migration, needs approval). `tests/test_df_coc_custody_seal.py` (5 tests); with `test_phase3b2_integrity_gaps` and `test_reconstruction_and_reports`: 16 OK. Backup `backup_df_coc_20261129_095320`. | `test_df_coc_*` |
| DF-GK | Gatekeeper lifecycle with valid transitions and atomic updates | IMPLEMENTED, NOT FULLY VERIFIED | `services/gatekeeper/gatekeeper.py`: UPLOADED, REGISTERED, VALIDATING, EXAMINING, REVIEW_REQUIRED, CLEARED_FOR_PROCESSING, PROCESSING, PROCESSED, FAILED, QUARANTINED, CANCELLED, plus `ALLOWED_TRANSITIONS`; leaving quarantine needs re-validation | Directive-to-existing mapping (Q6): RECEIVED→UPLOADED, HASHED/VALIDATED→REGISTERED/VALIDATING, FORENSIC_REVIEWED→REVIEW_REQUIRED, APPROVED_FOR_ANALYSIS→CLEARED_FOR_PROCESSING, COMPLETED→PROCESSED, REJECTED→QUARANTINED. Rejected uploads are deleted (Q7). Prove transition atomicity under concurrency. | `test_p2_2_gatekeeper_upload_compatibility`, `test_phase3b_*` |
| DEF-DOC-CODE | Document text: ordinary words read as reference codes | COMPLETE AND VERIFIED (2026-11-28) | `extract_forensic_entities` matched `(ID|REF|INV|AUTH|TXN|NO|POLICE)` case-insensitively with no separator, so "Nothing", "nobody", "Identify", "inventory" and "No problem" were codes, and `classify_document_type` then called such text an identification badge. Now a separator (or a digit) and at least one digit in the code are required. All-letter codes ("AUTH: XKCDQ") are no longer found, a precision-over-recall choice. "POLICE #A7741" and "REF : 88AB12" are now found. Backup `backup_m8b_codes_20261128_223626`. 2 of the 6 new tests fail on the old pattern. |
| DEF-AUTH-SCORE | Invented "authenticity score" in the unified forensic report | COMPLETE AND VERIFIED (2026-11-28) | `authenticity.run_authenticity_audit` (reachable through `unified_orchestrator`) returned `authenticity_score` 100/70/40 relabelled from the assessment (INCONCLUSIVE got 40), and the report test DF_AUTH_SCREEN read "Authenticity score=100" for a recording with no anomaly. Now the score is `None` with `assessment_basis`, and the summary gives the assessment, the number of moderate or strong findings and "No anomaly does not prove that a recording is genuine". **Media Authenticity page:** still not in the navigation; the fixed confidences 0.72-0.92 are only in `_legacy_run_authenticity_audit` and its helpers, which nothing calls (checked by search), so they reach no user. Left unreachable. `tests/test_m6b_no_authenticity_score.py` (2 tests, both fail on the old code; one runs a real unified examination). Backup `backup_m6b_authscore_20261128_230806`. |
| DEF-EVAL-01 | Evaluation page crashed with the real data | COMPLETE AND VERIFIED (2026-11-28) | Found by the PERF measurement, not by any test (tests use empty databases): `evaluation.results.list_results` read every JSON file under `outputs/evaluation/`, including the glTF validator report in `reconstruction_3d_captures/`, and the page failed with `KeyError: 'suite'`. Now only files with a `suite` are listed (the report is left in place) and the page tolerates missing fields. `tests/test_m15c_evaluation_page.py` (2 tests, both fail on the old code with that error). Backup `backup_m15c_eval_20261128_232758`. |
| DF-WS | Six forensic workstations: purpose, input, processing, output, persistence, custody, controls, errors | PARTIAL (audited 2026-11-28, see 3.2a) | The six "TRACE-AI 2.0" workstations: Media Authenticity, Acoustic Forensics, Coverage Analysis, Hypothesis Lab, Enhancement Studio, Document Forensics | Hypothesis Lab and Document Forensics fixed this session; Media Authenticity open (unreachable page, fixed confidences) | `test_m5_*` |
| DF-DEF | Known forensic defects | COMPLETE AND VERIFIED (2026-11-28) | DEF-DF-01: no "court-admissible" wording left in services or UI. DEF-DF-02: a hash mismatch now quarantines through `escalate_hash_mismatch` (already fixed). DEF-EI-04: the ambient-noise event has no confidence and stays Pending (already fixed). **DEF-DF-03 fixed this session:** `unified_orchestrator._map_video_status` decided from summary text; in the real data, 150 of 612 completed test summaries contain a trigger word ("0 suspicious continuity finding(s)", "Re-encoding alone is not treated as tampering"). Those were shown as WARNING and sent clean evidence to REVIEW_REQUIRED, while a real finding with neutral wording showed PASS. Status now comes from moderate/strong findings, the rule the examination itself uses. Evidence without an investigation is refused instead of being filed under `INV-2026-HQ-0941`. | Small remaining inconsistency: a cached result lists the T01 hash test, a fresh run reports it separately | `test_m5_*` |

### 3.2a Forensic workstation audit (2026-11-28)

| Workstation | Purpose and processing | Case scoping | Findings | Status |
|---|---|---|---|---|
| Media Authenticity | Older heuristic tamper engine (`services/forensics/authenticity.py`) | Page uses the selected case | **The page is not in the navigation**, so it cannot be opened. The service has fixed confidences 0.92/0.88/0.85/0.79/0.72 per anomaly type (KI-06). The 11-test examination in Forensic Integrity replaces it. | OPEN: decide to remove the page or route it to the examination; replace fixed confidences with measured values or none |
| Acoustic Forensics | Waveform, mel-spectrogram, clipping, silence, discontinuities, PANNs events; investigator verdicts | Scoped (selected case, case-keyed widgets, review checks the case) | No fabricated confidence on the baseline event | IMPLEMENTED, NOT FULLY VERIFIED |
| Coverage Analysis | Blind spots and stream interruptions from the case's recordings | Scoped | Service still defaults to `INV-2026-HQ-0941` when called without a case (the page always passes one) | IMPLEMENTED, NOT FULLY VERIFIED |
| Hypothesis Lab | Investigator hypothesis; keyword match against observations and acoustic events; consistency score | **Was not scoped.** Fixed. | Fixed: evaluation read every case's observations and acoustic events; a "missing expected evidence" rule invented counter-evidence (fixed relevance 0.85) whenever no camera was named `CAM-01`; link IDs ignored the hypothesis, so a second hypothesis took over the first one's links (the real data has 1 link left for its 2 hypotheses); `INSERT OR REPLACE` let a reused ID overwrite another case's hypothesis; default case `INV-2026-HQ-0941`; title and description placed in HTML unescaped. The relevance score is still keyword overlap: a lead, not evidence. | IMPLEMENTED, NOT FULLY VERIFIED |
| Enhancement Studio | Enhanced copies of frames with the operations listed; originals untouched | Scoped (case frames only) | — | IMPLEMENTED, NOT FULLY VERIFIED |
| Document Forensics | EXIF, text-region segmentation, regex entities from investigator-typed text, full-text search | **Was not scoped.** Fixed. | Fixed: every artifact was saved under a hard-coded source `d1b5c159282f`; the file list showed every case's photos and frames; listing and search covered all cases; default case HQ-0941; a fixed confidence of 0.88 although no OCR runs; typed text placed in HTML unescaped. No OCR exists: the "extracted text" is typed by the investigator or is a segmentation summary. | IMPLEMENTED, NOT FULLY VERIFIED (Q12) |

Remaining default-case fallbacks (`INV-2026-HQ-0941`), re-checked 2026-11-28: `coverage_analyzer` and the public `run_authenticity_audit` already refuse a missing or invalid case (Phase 3C.2.3 tests); `detect_sound_events` no longer defaults (fixed). Left on purpose: the gatekeeper's three fallbacks, used only when quarantining or recording custody for a source that has no case. Quarantine must not fail, and the lifecycle table needs a case, so an "unassigned" case record would be needed first (decision). `db_manager` column defaults are schema (migration). Every UI path audited so far passes a validated case; the service defaults should still be removed one module at a time.

### 3.3 Audio, speech and language intelligence (ROXANNE-inspired)

See `TRACE_AI_ROXANNE_COMPARISON.md` for the full matrix with sources. Summary:

| ID | Requirement | Status | Next action |
|---|---|---|---|
| AUD-ASR | Multilingual ASR with translation | IMPLEMENTED, NOT FULLY VERIFIED | `whisper_transcriber.py` (faster-whisper, CPU int8). **Fixed 2026-11-28:** only the tiny model is installed (`models/whisper_tiny`), and every request silently ran it while the page and the audit log named the requested size ("model base"). Now the page shows and the log records the model that ran ("tiny (requested base; only tiny is installed)"); a size installed under `models/whisper_<size>` runs as asked; nothing is downloaded while a local model exists. A segment's "Confidence" is now Whisper's mean word probability (uncalibrated) instead of the language-detection probability. WER on real labelled speech still to be measured; installing `base` needs a benchmark first (Q10). |
| AUD-VAD | Voice activity detection | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28) | `services/audio/speech_regions.py` uses the Silero VAD bundled with faster-whisper (no new install) to list speech regions and silences per recording, saved as a derived JSON file tied to the audio's SHA-256. The Audio page has a "Find speech regions" button (a video's audio track is extracted first), and each run is written to the audit log. Known answer on synthetic speech: two sentences after 2 s, between 3 s and before 2 s of silence give 2 regions, each starting within 0.5 s of its sentence and inside its window; 5 s of near-silence gives 0 regions. Not measured on real recordings. `tests/test_m7b_speech_regions.py` (5 tests). Backup `backup_m7b_vad_20261128_232527`. |
| AUD-WTS | Word-level timestamps | COMPLETE AND VERIFIED (2026-11-28) | `word_timestamps=True`. Words, times and probabilities go to a derived file per recording (`outputs/audio_evidence/<source>_word_timings.json`, written atomically, with the audio's SHA-256, model and vocabulary); no schema change. Shown on the Audio Analysis page. Tested on synthetic speech (`test_m7_speech_provenance`). |
| AUD-VOC | Vocabulary boosting / domain terms | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28) | Per-case "Investigator vocabulary" field on Audio Analysis, passed as Whisper `hotwords`; recorded in the audit log and the word-timings file. **Synthetic measurement** (3 Windows text-to-speech sentences, tiny model, CPU): listed terms recognised 3/11 without, 10/11 with the vocabulary; 0 of 11 unrelated listed terms were inserted into audio that did not contain them; the vocabulary added stray commas. Not yet measured on real recordings. |
| AUD-LID | Language identification | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28) | Per speech region: Whisper `detect_language` on that region (installed tiny model), with its probability. Regions under 1 s get no guess ("too short to tell"). Both synthetic English regions were detected as `en` with probability > 0.5. Code-switching and accuracy on real multilingual speech are not measured. |
| AUD-DIA | Speaker diarization, speaker turns, anonymous clustering | NOT IMPLEMENTED | Evaluate an ONNX speaker-embedding model (onnxruntime is installed) plus clustering; labels anonymous per recording |
| AUD-SID | Speaker identification, voiceprints, comparison | BLOCKED (Q2) | — |
| AUD-ACC | Accent analysis | BLOCKED (Q3) | — |
| AUD-SQ | Speech quality assessment | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | Each speech region now carries an SNR in dB against the recording's own silences (at least 0.5 s needed; empty for digital silence) and its clipped-sample share; the recording's noise floor in dBFS is stored. Shown in the Audio page's speech-region table with a rule-of-thumb note (below about 10 dB transcription errors become common), not presented as accuracy. Known answers: 0.3 tone in 0.003 noise gives 37.0 dB +/- 0.5; clipping and no-noise cases. `tests/test_aud_sq_speech_quality.py` (4 tests); with `test_m7b_*` and `test_m10_*`: 11 OK. Backup `backup_aud_sq_20261129_095640`. |
| AUD-BATCH | Batch audio processing | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | New `services/audio/batch_transcription.py`: one background worker transcribes all of a case's audio and CCTV recordings as one job (database path and recordings captured at submission; case ownership re-checked per recording; one active batch per case). Each recording is saved, marked and audited like the single-recording button (audit names the batch). A failed recording does not stop the batch; a CCTV file without sound is reported. Cancel takes effect between recordings. Status files survive restarts (INTERRUPTED when the server stopped). Audio page: start button, live progress, cancel, latest-batch table. `tests/test_aud_batch_transcription.py` (4 tests, Whisper faked); with the audio suites 23 OK. Backup `backup_aud_batch_20261129_102016`. |
| NLP-NER | Entity extraction (person, location, organisation), multilingual | PARTIAL (2026-11-28): rule-based only | `services/audio/transcript_mentions.py` finds pattern mentions (dates, times, money, phone numbers, reference codes) and the investigator's vocabulary terms, each tied to its segment (recording, time, observation ID). **Not NER**: names, places and organisations are found only if the investigator lists them; a test confirms no name is invented. A model (spaCy or transformers) is still needed for real NER (Q10). |
| NLP-TOP | Topic detection | PARTIAL: first step IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | `services/audio/transcript_topics.py`: frequent content words and two-word phrases (stop words removed; a word covered by a repeated phrase is not listed twice) across the case's transcripts, each with its recordings and segments. Audio page "Frequent words and phrases" panel, labelled as counts, not a topic model. Real topic modelling still needs a model (Q10). `tests/test_nlp_top_terms.py` (3 tests, including the page with case isolation). Backup `backup_nlp_top_20261129_102329`. |
| NLP-REL | Relation extraction | NOT IMPLEMENTED | After NER |
| NLP-COREF | Coreference | NOT IMPLEMENTED | Heavy; evaluate after NER |
| NLP-MEN | Mention networks | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | Audio page mention index and shared mentions (2026-11-28); **now in the Evidence Graph**: a new node type "Spoken term" (ESTIMATED; a word in model-made text, never a person) and the relation `MENTIONS` (rule origin, provenance = the transcript observation) from every transcript segment to the dates, times, amounts, phone numbers, codes and investigator vocabulary terms it contains. The vocabulary is the one recorded with that recording's transcription. Shared terms connect segments and recordings, so evidence paths can run through them. Built per case (isolation unchanged). Real data: all pages render for all 5 cases (`test_m15d`); the real case's 2 transcripts contain no such terms. `tests/test_grf_spoken_terms.py` (4 tests); with the graph and accessibility suites: 40 OK. Backup `backup_grf_mentions_20261129_095912`. |
| NLP-SEARCH | Transcript search | COMPLETE AND VERIFIED (2026-11-28) | Audio page "Search these transcripts": whole-word, case-insensitive search of the original text and the English translation of the selected case's (and chosen recordings') transcripts. `tests/test_m8_transcript_mentions.py` (6 tests, including an AppTest page check with two cases). |
| NLP-AUTH | Authorship attribution | BLOCKED (Q4) | — |
| SPK-WS | Speaker intelligence workspace | NOT IMPLEMENTED | After AUD-DIA |
| AV-SYNC | Audio-video sync, speaker or transcript to video moment | PARTIAL | `core/timebase.py` anchors, cross-modal proposals (`cross_modal_correlation.py`); per-word or per-turn alignment missing **2026-11-29:** for a CCTV file's own audio track, each speech region (Silero VAD) is listed with the camera detections of the same file inside it (`speech_regions.regions_with_detections`, 0.5 s margin), on the Audio page, labelled as a co-occurrence on one clock, not evidence of who spoke. Other recordings are never mixed in. `tests/test_m10_av_sync.py` (2 tests; new function). Backup `backup_m10_avsync_20261129_005731`. |
| AV-FACE | Face matching | BLOCKED (Q1) | — |
| AV-SCENE | Scene matching | NOT IMPLEMENTED | Needs image embeddings (shared with FND-CLIP) |
| AV-GEO | Geographic metadata | PARTIAL | EXIF GPS extraction in image and document forensics; not on the graph or a map |

### 3.4 Evidence Graph and network analysis

| ID | Requirement | Status | Exists | Next action |
|---|---|---|---|---|
| GRF-ENT | Entities: sources, observations, tracks, audio, transcripts, locations, events, relationships | PARTIAL | `services/evidence_graph/engine.py`, `schema.py` | Speaker, voice-comparison and named-entity nodes wait for AUD-DIA and NLP-NER |
| GRF-SCOPE | Case scoping and isolation | COMPLETE AND VERIFIED | `load_case_data(investigation_id=…)`, Phase 3C.2.x and P1 tests | — |
| GRF-CEN | Degree, betweenness, closeness | COMPLETE AND VERIFIED (2026-11-28) | `analysis.key_evidence` now reports closeness too; `METRIC_MEANING` and `METRIC_LIMITS` are shown on the page ("not a measure of importance or involvement, and says nothing about any person") | — |
| GRF-COM | Community detection | COMPLETE AND VERIFIED (2026-11-29) | `analysis.evidence_communities` (unweighted Louvain, deterministic sorted node order, memoised on graph) + interpretation notes in UI | — |
| GRF-SCALE | Large-graph centrality & community scalability (KI-19) | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | `services/evidence_graph/analysis.py`: unweighted Louvain (`weight=None`), graph-keyed `_memo` caching, `BETWEENNESS_SAMPLE = 200` with `centrality_basis()` disclosure, 2-hop neighbourhood scan for `link_proposals()` instead of $O(V^2)$ all-pairs. `ui/pages/evidence_graph.py` and `ui/pages/dashboard.py` display `centrality_basis()` caption. `tests/test_m9_graph_metrics.py::GraphPageTests::test_grf_scale_unweighted_louvain_memoisation_and_sampled_basis`. Backup `backup_grf_scale_20261129_111247`. | `test_m9_graph_metrics`, `test_m9b_graph_workspaces`, `test_m9c_graph_over_time`, `test_evidence_graph` (31 OK) |
| GRF-TMP | Temporal network analysis, multi-hop exploration | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-29) | Existing: `nodes_in_window`, `chronological`, `neighbourhood`, `evidence_path`, time-window filter, expand depth. New: `activity_over_time` (timed items per recording and time bin, each recording on its own clock, structural and untimed nodes excluded) and `entity_time_spans` (first and last sighting of each tracked entity, ESTIMATED), on a new "Over time" tab with a bin chooser, table and chart, plus a note that recordings are not aligned without an anchored start. Known-answer tests on a synthetic graph and a page test (`tests/test_m9c_graph_over_time.py`, 3 tests; new functions). Not verified on a large real case. Backup `backup_m9c_temporal_20261129_004138`. |
| GRF-LP | Link prediction, outlier detection, relationship strength, cross-network merging | PARTIAL (2026-11-28) | `analysis.link_proposals`: Adamic-Adar over evidential links, cameras/files/locations and registry links excluded, labelled "PROPOSAL ONLY", never stored. `analysis.isolated_evidence` lists evidence linked to nothing but its camera or file. Both are on the Evidence Graph page behind opt-in checkboxes. | Relationship strength beyond confidence, attribute-based outliers and cross-network merging are not implemented; link proposals have no measured precision (no labelled relationships to measure against) |
| GRF-UI | Search, filters, expand/collapse, details, provenance, review | PARTIAL | Cytoscape.js viewer with review-status filter | Re-check DEF-GRF-04 (demo shortcuts, 400-node truncation, eager centrality) |
| GRF-WS | Saved workspaces, graph export | COMPLETE AND VERIFIED (2026-11-28) | Export existed (HTML, GraphML, CSV). New `services/evidence_graph/workspaces.py`: a named view (scope, filters, time window, layout, focus item, depth, note) is saved as `<outputs>/graph_workspaces/<case>/<id>.json` (atomic). Saving a name again adds a version, and nothing is overwritten or deleted. Each file records its investigation and only that case lists or loads it. A scope recording from another case is refused. Values the graph no longer offers are dropped and reported. The page has a "Saved views" expander (save, restore, download JSON). Restoring changes only the view. The page also uses the validated `active_investigation_id()`, drops stale selections and focus items, and clamps time windows. `tests/test_m9b_graph_workspaces.py`: 6 tests, with the graph suites 27 OK; the 2 page tests fail on the old page. Backup `backup_m9b_workspaces_20261128_225740`. |
| GRF-BIDI | Bidirectional navigation (node ↔ source evidence) | IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | Repository evidence record and Original files: "Open in the Evidence Graph" (focuses that node, whole-case scope). Graph selected item: "Open the evidence record" (observations and transcripts; the record is preselected) and "Open the original file record" (files). Streamlit cannot select a tab programmatically, so the page notes which tab to open. `tests/test_x_flow_navigation.py` (3 tests); with the graph and repository suites 38 OK. Backup `backup_grf_bidi_20261129_102507`. |

### 3.5 Hybrid 3D reconstruction

| ID | Requirement | Status | Exists | Next action |
|---|---|---|---|---|
| R3D-PIPE | Evidence selection → spec → Blender 5.3 → GLB → Three.js viewer | IMPLEMENTED, NOT FULLY VERIFIED | `scene_spec.py`, `blender_scene_compiler.py`, `scripts/blender_compile_scene.py`, `ui/components_3d/forensic_viewer.py` | `test_reconstruction_3d` compiles with real Blender when present; visual browser check pending |
| R3D-HYB | CCTV + written narrative + voice dictation inputs | IMPLEMENTED, NOT FULLY VERIFIED | `hybrid_3d_view.py`, narrative parser, voice input | Case-scoped since Phase 3C.2.2 |
| R3D-CLS | Element classification and provenance | KI-08 / DEF-EI-02 RE-VERIFIED FIXED (2026-11-29); Q5 open | Checked against the current code with new tests (`tests/test_r3d_cls_provenance.py`, 3 tests, no code change needed): a partly rejected track never draws its rejected detection; with dense samples that have no evidence record, entities, samples, events, links and markers carry no OBSERVED label (presence and position ESTIMATED); a dense run computed on a different file version (source hash mismatch) is not used. KI-04 (annotated keyframe in the viewer) also checked: the viewer uses the unannotated `_raw` copy. Open: Q5 (whether to add an INVESTIGATOR-CONFIRMED label). |
| R3D-VIS | Realistic characters, walking, running, interaction, object handling, lighting | PARTIAL | MPFB2 human, walk/idle from tracked speed | Running or object handling only when evidence records that action (blender skill rule 3); never synthesised |
| R3D-INT | Timeline scrubbing, playback, camera views, inspection, filters, comparison | PARTIAL | Forensic viewer timeline and views | **2026-11-29, comparison:** two compiled scenes of a case can be compared (recordings, calibration, dense runs, entities by camera-specific track ID, review counts, scene objects, links), with an optional side-by-side view (`spec_compare.py`; see the session log). Browser check of the side-by-side view pending. **2026-11-29, keyboard access:** in the forensic 3D viewer the category and layer chips and the event rows were click-only. They now take Tab focus and work with Enter or Space (`role=button`, `aria-label`, `aria-pressed` on toggles). The canvas takes focus, with arrow-key panning (`OrbitControls.listenToKeyEvents`) and a label pointing to the view buttons, Events list and Inspector. The evidence frame gets a descriptive `alt`. Playback buttons and the scrub bar were already native controls. `tests/test_m11_viewer_keyboard.py` (4 tests; 3 fail on the old viewer). All generated viewer scripts (forensic 3D, Cytoscape, PyVis, legacy 3D with hostile text) pass `node --check` (syntax only; no browser run). Backup `backup_m11_keyboard_20261129_000127`. |
| R3D-DEF | KI-04, KI-05, KI-12, KI-13, KI-14 | PARTIAL | Calibration now not applied across cases (Phase 3C.2.2); **KI-14 durable reference done 2026-11-29 without a DB table** (`reconstruction_registry.py`) | Keyframe hashes, calibration keyed by source and resolution; scene objects still have no graph node (KI-14 remainder) |

### 3.6 PROTECT

| ID | Requirement | Status | Exists | Next action |
|---|---|---|---|---|
| PRO-RTSP | RTSP ingestion and reconnection | IMPLEMENTED, NOT FULLY VERIFIED | `live_monitor.py`, `BoundedCameraMonitor` | Physical multi-camera RTSP test NOT EXECUTED (no hardware) |
| PRO-DET | Detection, tracking, zones, intrusion, rules | IMPLEMENTED, NOT FULLY VERIFIED | `protect_engine.py`, `threat_engine.py` | Weapons model absent (DEF-PRO-01) |
| PRO-ALR | Alert centre, local notifications | COMPLETE AND VERIFIED (local only) | C2: `LOGGED_LOCAL` / `SIMULATION_SANDBOX`, never `DELIVERED` | External delivery gated (Phase 5) |
| PRO-AC | Acoustic alerts in the simulation | COMPLETE AND VERIFIED (2026-11-28) | Was broken: `protect_engine` called `detect_sound_events(samples, sr)` without `source_id`; the `TypeError` was swallowed, so no acoustic alert was ever produced. The code also read the wrong field names and used fixed risk scores 92/78. Now an alert is raised only for a measured impulse (fast rise, high peak-to-mean ratio), with the rule-based label marked as having no model confidence, and a risk score from `compute_incident_risk_score` (which now accepts no confidence and records "not applied"). Failures are logged as warnings. **Also fixed:** the acoustic rules attached invented confidences (0.65-0.82) to each label; they now report none (`NOT_MEASURED_RULE_BASED_LABEL`) and keep the measured values. | `test_m12_protect_acoustic` (3; all fail on the old code) |
| PRO-SIM | Simulation sandbox | COMPLETE AND VERIFIED | `test_p2_1_protect_simulation_model`, `test_phase3c1_protect` | — |
| PRO-REC | Event recording with hashes | IMPLEMENTED, NOT FULLY VERIFIED | `finalize_segment_with_hash` | Long-running stream test |
| PRO-LINK | Alert → investigation evidence | COMPLETE AND VERIFIED (2026-11-28) | `import_protect_alert_to_investigate` | **Fixed:** every import went to `INV-2026-HQ-0941` (the page passed no case). Record IDs used the first 8 characters of the alert ID, so `ALT-SIM-…` alerts shared one record, and a second import replaced its file path but kept the old SHA-256. The `src_prot_` prefix hid imports from every case list. A confidence of 0.85, a box `[0, 0, 100, 100]` and track `TRK-01` were invented. Now: a valid selected case is required (button disabled without one); IDs come from the whole alert ID; no move to another case; no re-registration of a changed snapshot; no unhashed record; only stored alert values. The two existing real records `src_prot_ALT-SIM-` and `src_prot_ALT-UNIT` (both under HQ-0941) are left unchanged. |
| PRO-LONG | Long-running streams, failure recovery | PARTIAL (2026-11-28): simulation soak executed; physical RTSP and multi-hour runs NOT EXECUTED | 10-minute PROTECT simulation soak (2026-11-28 23:40-23:50, isolated temporary databases, RTX 3050, `m0/soak_protect.py`, data in `m0/soak_protect.json`): 587 chunks, 17 610 frames; frame rate steady (29.4 frames/s in the first quarter, 29.6 in the last); process memory 1351 MB at start, 1382-1402 MB in the second half (trend 0.12 MB/min, levelled off after the first minutes); GPU memory peaks at 60 MB per chunk and is released between chunks, even though YOLO is reloaded for every chunk; queue never above 0, 0 dropped frames. Recovery: an unreadable source marks the camera disconnected (`SIMULATION_FILE_UNREADABLE`) and the next good chunk reconnects it (reconnect count 1). The synthetic stream has no real person, so no alerts were expected or raised. | — |

### 3.7 Cross-module architecture

| ID | Requirement | Status | Next action |
|---|---|---|---|
| X-EVID | One evidence identity and provenance model | PARTIAL (2026-11-29): one read-only identity view | `case_scope.evidence_identity(case, source)` collects everything held for one original file of the case: the source and its SHA-256 at intake, whether the file is on disk, observations, forensic examinations, chain-of-custody events, processing jobs, derived files (word timings, speech regions) and the audit entries tied to it. A file of another case is refused. Repository > "Original files" shows it, even before any analysis; the page previously showed nothing for a case without observations and read the raw session value (now `active_investigation_id()`). Open: one shared identity key in every table (needs a migration). `tests/test_m13b_evidence_identity.py` (4 tests; all fail on the old code). Backup `backup_m13b_identity_20261129_001512`. |
| X-TIME | Synchronised timelines with clock uncertainty | PARTIAL | `core/timebase.py` anchors recordings with verified start times; transcripts, turns and alerts are not yet on one timeline **2026-11-29, alignment by sound across devices:** new `services/audio/av_alignment.py` estimates the clock offset between two recordings from shared sounds (onset envelopes at 10 ms, FFT cross-correlation, lags overlapping at least half the shorter recording) with an uncertainty (peak width) and quality (peak correlation, peak ratio, robust z). Only a CLEAR result is proposed: true match 0.976 / 9.7 / z 50.7 vs unrelated 0.08 / 1.0 / z 4-5. Settings > Evidence sources > "Align a recording by its sound": choose a reference (ideally with a verified start) and another recording (a CCTV file's audio is extracted). A proposal (reference start + offset, in milliseconds) is applied only when the investigator accepts it, through the case check in `update_source_metadata`, with an audit entry naming the method, offset, uncertainty and quality. **Fixed while building it:** the first version rated unrelated recordings CLEAR (chance correlations over short overlaps), corrected before integration; `update_source_metadata` truncated start times to whole seconds and now keeps milliseconds when given (whole-second entries unchanged; all consumers use `fromisoformat`). Limit: the uncertainty is recorded in the audit entry but not propagated into time comparisons. `tests/test_xtime_av_alignment.py` (5 tests, including the Settings accept flow and case isolation); all 130 tests touching start times or the timebase pass. Backups `backup_xtime_20261129_100542`, `backup_xtime_db_20261129_100719`. |
| X-JOBS | Shared background jobs: status, cancel, errors, cleanup | PARTIAL (2026-11-28): restart recovery for all three job systems; one status view | **Defect fixed:** `gatekeeper.recover_interrupted_jobs` existed but was never called, so a `processing_jobs` row left QUEUED/RUNNING by a stopped server made every later unified examination of that recording fail with DuplicateJobError, permanently. The real database has none now (checked read-only: 5 COMPLETED). Now recovery runs once per database per process before the first job is created or listed. The cutoff is the module load time, so this process's jobs are never touched. Examinations already recovered on start-up; FIND jobs now report INTERRUPTED (FND-A3). **View:** Settings > Background jobs shows this case's processing jobs, examinations still running and recent FIND searches (status only). **Open:** one shared job framework with cancellation for CCTV analysis and examinations. `tests/test_m13_job_recovery.py` (3 tests; on the old code the stuck job raises DuplicateJobError and the view is missing). Backup `backup_m13_jobs_20261128_231044`. |
| X-GPU | Shared GPU resources | IMPLEMENTED, NOT FULLY VERIFIED | = FND-C |
| X-FLOW | Evidence → analysis → graph → timeline → 3D → report navigation | PARTIAL | Page links exist; cross-links carrying the selected record are missing |

### 3.8 Database, security and evidence protection

| ID | Requirement | Status | Exists / next action |
|---|---|---|---|
| DB-SAFE | Safe SQLite access, transactions, thread isolation, captured contexts | COMPLETE AND VERIFIED | `get_db_connection` (WAL, foreign keys, commit/rollback), `scoped_master_db`, worker contexts; `test_p2_2_2_async_worker_db_isolation` |
| DB-MIG | Additive migrations, backups | IMPLEMENTED, NOT FULLY VERIFIED | Migrations 1-19 additive; `storage/backup_and_integrity.py`; no import-time migration |
| DB-RI | Referential integrity across the four databases | PARTIAL: read-only check IMPLEMENTED, INTEGRATED, TARGET-TESTED (2026-11-29) | New `storage/cross_db_integrity.py` (read-only, `mode=ro`, creates nothing) reports, per reference kind, references whose target no longer exists, with examples. Settings > "Database references" runs it on demand. **Real data (read-only, 2026-11-29 10:28):** 1 447 dangling references: events → recording 86/102, event members → observation 690/701, time anchors → recording 1/2, stored relationship endpoints 498/498, track associations → recording 172/216 (historical leftovers of removed or re-registered evidence, as KI-02/KI-03 recorded). Nothing was deleted or repaired; cleaning up needs the owner's decision. Master hash unchanged. `tests/test_db_ri_cross_references.py` (4 tests). Backup `backup_db_ri_20261129_102924`. |
| DEF-SET-01 | Settings page crashed for every selected investigation | COMPLETE AND VERIFIED (2026-11-28) | Found by pyflakes during the accessibility review: `ui/views/association_view.render_transit_settings` used `active_investigation_id` without importing it, so Settings raised `NameError` whenever a case was selected (reproduced with AppTest). The import was added. Backup `backup_m14d_settings_20261128_230434`; regression test in `test_m14c_accessibility` (fails on the old code). No earlier test opened Settings with a case. |
| SEC-PATH | Path traversal, unsafe filenames | IMPLEMENTED, NOT FULLY VERIFIED | `safe_filename` and regex cleaning; audit every path built from user input |
| SEC-UP | Upload validation, size limits, temporary-file cleanup | COMPLETE AND VERIFIED (2026-11-28) | FND-B, FND-B2 |
| SEC-XSRF | `enableXsrfProtection = false` in `.streamlit/config.toml` | COMPLETE AND VERIFIED (2026-11-29) | Now `true` (backup `backup_sec_xsrf_20261129_012253`). Browser checks on 2026-11-29 01:18-01:24 (owner-approved; scratch copies with empty data folders, Streamlit on localhost:8599, headless Chrome with its own temporary profile on 9333; both stopped gracefully, no process or port left): with XSRF on, Streamlit sets its XSRF cookie, a real browser upload is accepted (HTTP 204) and registered, and an upload without the token is refused with 403. With XSRF off (control) the same request gets 400, so the 403 comes from the XSRF check. On the real config copied from the working tree: case creation and selection, a CCTV upload into the selected case, its forensic examination (COMPLETED) and switching cases all work. Scripts `m0/xsrf_check.py`, `m0/xsrf_workflows.py`. |
| SEC-XSS | Script injection in viewers and pages | COMPLETE AND VERIFIED for the code paths found (2026-11-28) | Legacy 3D viewer (`ui/components_3d/detroit_viewer.py`): the event JSON was embedded in `<script>` without escaping `</` (hostile narrative text added 14 extra `</script>` tags), and the inspector placed every event field into `innerHTML` raw. Fixed with `</`/`<!--` escaping and an `esc()` around every field (`test_m14_viewer_escaping`; both tests fail on the old code). Already safe: the forensic 3D viewer and the Cytoscape graph viewer (escape helpers). Fixed earlier this session: Hypothesis Lab and Document Forensics pages. A browser confirmation is not executed (server start not permitted). |
| SEC-DESER | Unsafe deserialization (pickle, `torch.load`) | COMPLETE AND VERIFIED (2026-11-28) | No `pickle.load`, `eval`, `exec`, `yaml.load` or `shell=True` in services, UI, core or storage. The two direct `torch.load` calls (OSNet, PANNs) use `weights_only=True`. YOLO weights are loaded by Ultralytics from the local `yolov8n.pt`. |
| SEC-RTSP | RTSP credentials | PARTIAL | Masked on screen (`mask_rtsp_credentials`), but stored in plain text in `protect_cameras.rtsp_url`. Encrypting them needs a key store and a data migration (approval). Until then: use a camera account with view-only rights. |
| SEC-CLAIM | Overstated wording (for example an "ENCRYPTED" banner; "court-admissible") | COMPLETE AND VERIFIED for the UI text (2026-11-28) | Found and fixed 8 unsupported claims: header "ENCRYPTED // WAL ACTIVE" (nothing is encrypted; now "LOCAL SQLITE // NOT ENCRYPTED"); "Immutable" audit log, intake register, original and SHA-256 column (ordinary files and tables); "Re-computing ... verifies file authenticity" (a hash shows only that the file is unchanged since intake); enhancement copies "write-protected" with "hash chains for complete legal admissibility" (the original and copy hashes are recorded; nothing is write-protected or chained). `tests/test_m14b_review_scope_and_claims.py` scans `app.py` and `ui/` for these phrases. Service docstrings that say "immutable snapshot" describe frozen Python objects and are correct. |
| ISO-REV | Investigator review page scoped to the selected case | COMPLETE AND VERIFIED (2026-11-28) | `ui/pages/review.py` listed, edited, saved and exported every investigation's observations and the whole audit log. Now: no case means nothing is shown; observations come from the selected case only; the editor, filters and save button are keyed by case; ownership is re-checked when saving; the audit trail is `case_scope.audit_trail` with its scope note; the CSV is named after the case. Backup `backup_m14b_claims_review_20261128_222401`. 3 of the 4 new tests fail on the old page. |
| SEC-ACL | Evidence access control | NOT APPLICABLE now | Single-user demo, self-declared reviewer (C1/C3) |

### 3.9 UI/UX, performance, testing, documentation

| ID | Requirement | Status | Next action |
|---|---|---|---|
| UI-STAT | Statuses reflect backend state (QUEUED … REVIEW REQUIRED) | PARTIAL | FIND and forensic exams show real states; audit the other pages |
| UI-DECOR | No decorative or fabricated content | PARTIAL | Phase 3C.2.2 removed fixed "5 Feeds"/demo narrative defaults; audit the remaining pages |
| UI-A11Y | Accessibility | PARTIAL: static review done and fixed (2026-11-28); no browser or screen-reader test | Static WCAG 2.1 AA review of `app.py` and `ui/` (script `m0/a11y_audit.py`). **Fixed:** text colour `#64748b` was 4.18:1 on the page and 3.76:1 on panels (AA needs 4.5:1) in 4 places and the `--text-muted` token, now `#94a3b8` (6.98:1); the status dot pulsed forever (2.2.2), now 2 pulses, and all animation and transition is off under `prefers-reduced-motion`; Evidence Graph review status was colour-only (1.4.1), now also the border line (solid approved, dashed rejected, double flagged, dotted pending; dash patterns in the legacy view) with a caption explaining it; 15 evidence images had no text alternative (1.1.1) and the graph inspector's `<img>` had no `alt`, now all have captions or `alt`. **Checked, acceptable:** every other text colour is 4.5:1 or better on page and panels; two collapsed labels keep their label text for assistive technology. **Open:** the graph and 3D canvases are mouse-driven. Keyboard alternatives exist for the graph (search and focus, the Relationships and Selected item tabs, path finder) but not for 3D camera control. Fonts of 10-11 px in the HUD and viewers. Emoji in labels are read aloud. No screen-reader or keyboard-only session was run. `tests/test_m14c_accessibility.py` (6 tests; 5 fail on the old code). Backup `backup_m14c_a11y_20261128_230302`. |
| PERF | VRAM, CPU, RAM, decoding, DB writes, graph and 3D loading | PARTIAL (2026-11-28): page render times measured | Server-side render time of all 23 pages (AppTest, scratch clone of the real data, case `INV-2026-HQ-0941`: 3 sources, 13 observations; `m0/perf_pages.py`, results in `m0/perf_pages.json`): app start 5.74 s; warm render under 0.6 s for 19 pages; slowest PROTECT 7.41 s cold / 1.25 s warm, Incident reconstruction 2.29 / 1.05 s, Dashboard 1.77 / 0.47 s, FIND 1.24 / 0.23 s. Browser rendering is not included. Earlier: throughput 69.4 frames/s, 5-min video in 126.6 s. Not measured: large cases (hundreds of sources), graph rendering in the browser, 3D load in the browser. |
| TEST-UNIT / INT / E2E | Unit, integration, end-to-end workflows | PARTIAL | 297-test suite passes; the end-to-end workflows in section 11 of the directive are not yet scripted as one test |
| BENCH | Accuracy and performance with labelled ground truth | PARTIAL | Synthetic and small benchmarks only; 10/30/60-minute footage not available |
| DOC | Ledger, architecture, ROXANNE comparison, test, benchmark, security, user, installation, release reports | COMPLETE for this release (2026-11-28) | All nine written: `TRACE_AI_DEVELOPMENT_LEDGER.md`, `TRACE_AI_ARCHITECTURE.md`, `TRACE_AI_ROXANNE_COMPARISON.md`, `TRACE_AI_TEST_REPORT.md`, `TRACE_AI_BENCHMARK_REPORT.md` (stored measurements only), `TRACE_AI_SECURITY_REPORT.md`, `TRACE_AI_USER_GUIDE.md`, `TRACE_AI_INSTALLATION_GUIDE.md`, `TRACE_AI_RELEASE_REPORT.md` (final acceptance report). Not reviewed by a second person. |

---

## 4. Session log

### 2026-11-28: Milestones 0, 1 (gaps), 2, 3

- **Milestone 0.** Re-checked the baseline (section 1) and reconstructed the other agent's work.
  Ran the full suite on a clone (297 OK, 4 skipped). Built this register and the ROXANNE matrix.
- **Milestone 1: FIND background processing.** Verified Stage A/B and found two defects in the
  state machine; both are fixed in `services/find/finder_engine.py`:
  - a cancel that arrives while an unsupported-class search is finishing made the job FAILED
    with `InvalidJobTransitionError`;
  - a cancel arriving after completion bypassed the transition table silently. It is now an
    explicit, worker-only outcome with `cancel_requested_late` recorded and shown in the UI
    (`ui/pages/find_workspace.py`).
  Finished jobs are now bounded to 100 in memory; stored records are untouched.
- **Milestone 2: streaming uploads.** New `services/media/safe_upload.py`, used by FIND video,
  FIND reference image, PROTECT simulation and INVESTIGATE intake. Fixed the intake defect that
  registered a partial file under a hash it did not match.
- **Backups:** `backup_m1m2_20261128_*` (SHA-256 manifest).
- **Tests:** `tests/test_m1_m2_find_jobs_and_uploads.py` has 13 tests. All pass on the new code.
  On the old code, 7 fail: 5 on behaviour (including the two defects above) and 2 because the
  new names don't exist there. The memory measurement passes on both, which is why no memory
  saving is claimed.
- **Full suite with the Milestone 1-2 changes:** 310 tests, 1 failure, 4 skipped. The failure was
  in `tests/test_phase3c2_scoping.CctvTests`, a test written in Phase 3C.2 and unrelated to this
  session's changes. It clicked "Run detection" with the default selection, which is the first
  unprocessed recording by upload time. When the two seeded recordings fell in different
  seconds, only the second was analysed and a positive control failed. The helper now selects
  all of the case's recordings. One control now expects exactly one keyframe per analysed
  recording (two), instead of one. No assertion was removed. It passed three runs in a row.
- **Milestone 3: GPU coordination.** Inventory of model loads: YOLOv8n (`yolo_detector.load_model`;
  CCTV analysis, FIND, three PROTECT paths, dense trajectories), OSNet re-ID (CUDA, cached),
  PANNs CNN14 (CPU), Faster-Whisper (configured device, CPU by default). New
  `services/gpu_coordinator.py`. `yolo_detector.get_optimal_device()` delegates to it.
  `run_cctv_detection_tracking` and `extract_trajectories` are batch jobs, and the FIND worker
  holds a slot during its search (stage `WAITING_FOR_GPU` while it waits). Backups:
  `backup_m3_gpu_20261128_*`.
- **Tests:** `tests/test_m3_gpu_coordinator.py` (10 tests) passes. The end-to-end case runs CCTV
  analysis and a FIND search together on a machine with CUDA, using a fake model that records
  the device. Run as a standalone probe, the old code had 2 jobs on the GPU at once (80 of 80
  calls); the new code had at most 1 (40 calls on the GPU, 40 on the CPU after a 0.2 s wait).
- **Final full suite (all of today's changes, fresh clone with copied data):** 320 tests, OK,
  4 skipped (test videos not on disk). Real data afterwards: all four databases unchanged (file,
  schema and every table's rows); master DB SHA-256 still `3acd460a…`. HEAD unchanged; nothing
  committed. `sandbox/` unchanged.
### 2026-11-28 (continued): Milestone 5, first batch

- **Re-verified:** DEF-DF-01, DEF-DF-02 and DEF-EI-04 were already fixed in the current code.
- **Fixed:** DEF-DF-03 (`services/forensics/unified_orchestrator.py`), the PROTECT alert import
  (`services/protect/protect_engine.py`, `ui/pages/protect_workspace.py`), Hypothesis Lab
  (`services/forensics/hypothesis_lab.py`, `ui/pages/hypothesis_lab.py`) and Document Forensics
  (`services/forensics/document_forensics.py`, `ui/pages/document_forensics.py`). Details in 3.2,
  3.2a and PRO-LINK.
- **Existing test changed:** `tests/test_trace_ai_2_0.test_04_hypothesis_lab` now passes an
  investigation, which the service requires. No assertion changed.
- **Tests:** `tests/test_m5_forensic_status_and_protect_import.py`, 16 tests, all pass. On the
  old code 15 fail on behaviour. The sixteenth checks that cached and fresh results map the same
  way, and passes on both.
- **Backup:** `backup_m5_20261128_*` (SHA-256 manifest).

### 2026-11-28 (continued): Milestone 5 completion and Milestone 7, first batch

- **Full suite after the Milestone 5 batch:** 336 tests, OK, 4 skipped.
- **Default case removed** from `acoustic_forensics.detect_sound_events` (it saves nothing; the
  audit function files events under the source's case). New defect recorded: PRO-AC.
- **Milestone 7:** model provenance, word timings and investigator vocabulary
  (`services/audio/whisper_transcriber.py`, `ui/pages/audio_analysis.py`; backup
  `backup_m7_audio_20261128_*`). The old code loads `tiny` and logs "model base"; the new code
  loads `tiny` and logs "model tiny (requested base; only tiny is installed)".
- **Tests:** `tests/test_m7_speech_provenance.py`, 6 tests, all pass. On the old code all 6 fail
  only because the new functions and parameters don't exist. The model behaviour above was
  shown with a separate probe. The speech tests synthesise audio with the local Windows voice
  and are skipped where that or the tiny model is missing. The test copy now includes
  `models/whisper_tiny`, so tests never download a model.

### Verification checkpoint, 2026-11-28 17:10 (after Milestones 0-3, 5 and 7, first batch)

- **Full suite:** 343 tests, **0 failures, 0 errors, 4 skipped**. The skips are 2 x "Mixkit test
  video not found on disk" and 2 x "Required test videos not found on disk" in
  `test_platform_expansion`. Run on a fresh clone with copied data (`unittest discover`,
  17:00-17:08). No duplicate run was started.
- **Database integrity (read-only):** all four databases have `integrity_check` ok, 0
  `foreign_key_check` violations and empty WAL files. Master: schema 19, 51 tables, 5
  investigations, 11 sources, 30 observations, max audit `log_id` 1975, with entry 1975
  unchanged. Master SHA-256 is `3acd460adba8b7aface7881eb3380bb902c90f44aa282ef05cb555e315168a1e`,
  identical to the session start.
- **Real data vs the session baseline:** all four databases have the same file hash, schema and
  per-table row hashes. Protected folders (database, uploads, outputs, backups): 1754 → 1782
  files; 28 added, all inside this session's backup folders; 0 removed; 0 modified.
- **Backups:** every backup folder with a manifest verifies with 0 mismatched and 0 missing:
  `backup_m1m2_20261128_160330`, `backup_m3_gpu_20261128_161520`,
  `backup_m5_20261128_163719`, `backup_m5b_20261128_165041`, `backup_m7_audio_20261128_165255`,
  plus the earlier `backup_phase3c22_20261127_152819`, `backup_phase3c23_20261127` and
  `backup_phase3c2_remediation_20261127_145147`. Two copies added after their manifest was
  written are listed in `MANIFEST_ADDITIONS.sha256` (m3: `tests/test_phase3c2_scoping.py`;
  m5: `tests/test_trace_ai_2_0.py`).
- **Git:** branch `main`, HEAD `4a130c5` unchanged, nothing committed. Status: 97 entries at
  session start, 113 now. The 16 added entries are this session's files:
  - modified: `whisper_transcriber.py`, `yolo_detector.py`, `document_forensics.py` (service),
    `hypothesis_lab.py` (service), `media_processor.py`, `trajectory.py`,
    `ui/pages/document_forensics.py`, `ui/pages/hypothesis_lab.py`;
  - new: the two ledger documents, `gpu_coordinator.py`, `safe_upload.py`, four test files.
  Files already modified before the session and changed again: `acoustic_forensics.py`,
  `finder_engine.py`, `unified_orchestrator.py`, `protect_engine.py`, `audio_analysis.py`,
  `find_workspace.py`, `protect_workspace.py`, `settings.py`, `test_phase3c2_scoping.py`,
  `test_trace_ai_2_0.py`. No other source file changed.
- **`sandbox/`:** unchanged (175 files), still awaiting a deletion decision (Q9).

### 2026-11-28 17:15: rejected uploads kept in quarantine (Milestones 5-6)

- `services/media/safe_upload.quarantine_rejected` moves a rejected upload byte-for-byte (a
  rename; across drives it copies, verifies the hash, then removes the source) into
  `outputs/quarantine/<date>/`. It writes a `.rejection.json` record (SHA-256, size, reason,
  context, time) and logs "Upload rejected and quarantined". It is used by the FIND video upload
  and the PROTECT simulation upload, which deleted the file before. It is also used by
  INVESTIGATE intake for an unreadable video, which was left unregistered under its evidence
  name; only a file the call itself wrote is moved, never an identical one already there.
- Backup: `backup_m6_quarantine_20261128_171113`.
- Tests: `tests/test_m6_quarantine.py`, 4 tests, all pass with the 18 related upload and
  gatekeeper tests. On the old code 3 fail; the fourth (an existing file is not moved) passes on
  both.
- **Next exact action:** see the next entry.

### 2026-11-28 17:25: PRO-AC fixed (Milestone 12)

- Files: `services/audio/acoustic_forensics.py`, `services/protect/threat_engine.py`,
  `services/protect/protect_engine.py`; backup `backup_m12_acoustic_20261128_*`.
- Tests: `tests/test_m12_protect_acoustic.py` (3 tests) passes with the PROTECT suites
  (`test_p2_1_protect_simulation_model`, `test_phase3c1_protect`) and `test_m5_*`: 27 tests OK.
  All 3 new tests fail on the old code (invented 0.72; `None` not supported; 0 acoustic alerts).
- **Next exact action:** see the next entry.

### 2026-11-28 17:30: Evidence Graph metrics (Milestone 9, first batch)

- Files: `services/evidence_graph/analysis.py`, `ui/pages/evidence_graph.py`; backup
  `backup_m9_graph_20261128_171747`.
- Tests: `tests/test_m9_graph_metrics.py` (5 tests; synthetic graphs with known answers, plus a
  page check). Passes with `test_evidence_graph`: 21 tests OK. On the old code all 5 error,
  because these are new functions, not defect fixes.
- **Next exact action:** see the next entry.

### 2026-11-28 17:40: security batch (Milestone 14)

- The XSRF check was blocked by the permission classifier (see SEC-XSRF). The command did not
  run: nothing was created, started or left listening.
- Fixed the legacy 3D viewer injection (SEC-XSS); backup `backup_m14_viewer_20261128_172348`;
  `tests/test_m14_viewer_escaping.py` (2 tests).
- Audited deserialization (SEC-DESER, clean) and RTSP storage (SEC-RTSP, plain text, needs a
  migration).
- Written: `TRACE_AI_ARCHITECTURE.md` and `TRACE_AI_BENCHMARK_REPORT.md` (measured results only).
- A full-suite run started at 17:23 from a clone taken before the viewer fix. One more run is
  needed after the remaining documents.
- **Next exact action:** write `TRACE_AI_SECURITY_REPORT.md`, `TRACE_AI_TEST_REPORT.md`,
  `TRACE_AI_USER_GUIDE.md`, `TRACE_AI_INSTALLATION_GUIDE.md`; run the final full suite and
  preservation checks; then write `TRACE_AI_RELEASE_REPORT.md` (final acceptance report).

- *(Superseded: an older "next action" from the Milestone 0-3 entry, which ended up here. DF-WS,
  quarantine, DEF-DF-01..03, DEF-EI-04 and PRO-LINK are done (entries above); SEC-XSRF is
  blocked; Milestone 4 still needs a benchmark plan and models.)*

### 2026-11-28 17:35-22:16: safe pause, interrupted suite, resumption

- **17:35, pause requested.** The final full suite (clone `p3c22/final2`, started 17:32) was
  left running because it works only in its clone. The Claude Code session ended at about
  17:37, before this pause entry was written, and the suite ended with it. Its log stops at
  17:37:22 inside `test_phase3c22_isolation`, with no summary line. **Partial result only:** 253
  tests reported ok, 0 failures, 0 errors. That includes all 60 tests added this session
  (`test_m1_m2_*` 13, `test_m3_*` 10, `test_m5_*` 17, `test_m6_*` 4, `test_m7_*` 6, `test_m9_*`
  5, `test_m12_*` 3, `test_m14_*` 2). **It is not a full-suite result.**
- **22:16, resumption checks (read-only):** no Python, Streamlit, Chrome or Blender process is
  running. Git: branch `main`, HEAD `4a130c5`, nothing committed, 126 status entries, identical
  to the 17:35 capture (`scratchpad/m0/git_pause.txt`). The last real-data verification is still
  the 17:10 checkpoint. Re-checking is the next step.
- **Source files changed this session**, compared with each file's earliest session backup
  (`cmp`): `finder_engine.py`, `media_processor.py`, `protect_engine.py`, `intake.py`,
  `safe_upload.py` (new at 16:03, changed at 17:11), `yolo_detector.py`, `trajectory.py`,
  `document_forensics.py` and `hypothesis_lab.py` (service and page), `unified_orchestrator.py`,
  `acoustic_forensics.py`, `whisper_transcriber.py`, `threat_engine.py`,
  `evidence_graph/analysis.py`, `ui/components_3d/detroit_viewer.py`, `ui/pages/`
  (`find_workspace`, `settings`, `protect_workspace`, `audio_analysis`, `evidence_graph`),
  `tests/test_phase3c2_scoping.py`, `tests/test_trace_ai_2_0.py`, `README.md`. `core/config.py`
  was backed up but is unchanged. **New:** `services/gpu_coordinator.py`,
  `services/media/safe_upload.py`, 8 test files (above), 7 documents (`TRACE_AI_*.md`).
- 22:20: full suite started on clone `final3` (taken before the next batch).
- **22:22-22:35, SEC-CLAIM and ISO-REV fixed** (register rows in 3.8). Files:
  `ui/pages/review.py`, `app.py`, `ui/pages/dashboard.py`, `ui/pages/forensic_integrity.py`,
  `ui/pages/enhancement_studio.py`; new `tests/test_m14b_review_scope_and_claims.py` (4 tests:
  4 OK on the new code; on the old code 3 fail and the save smoke test passes, as designed).
  Backup `backup_m14b_claims_review_20261128_222401` (5 files, manifest verified).
- **22:31, full suite on `final3`** (clone of the tree as paused, before the 22:22 batch): **357 tests, 356 OK, 1 error, 4
  skipped** (the same 4 missing-video skips). The error: `test_platform_expansion` `test_36` raised StopIteration because
  `threat_engine.evaluate_security_event_multi_stage` classifies an intrusion between 22:00 and 06:00 local time as
  `SCHEDULE_ENTRY` (by design) and the test did not fix the hour. The suite ran at 22:21-22:31; the earlier runs were at about
  17:00. This is an older test defect that depends on the time of day, not a regression. Fixed by passing `current_hour=14`
  (the daytime the test assumed), plus a new `test_35b` covering 14:00 → ZONE_INTRUSION and 23:00/03:00 → SCHEDULE_ENTRY.
  Both pass at 22:33. Backup `backup_m15b_clock_20261128_223312`.
- **22:24-22:33, FND-A3 implemented** (register row in 3.1). Files: `services/find/finder_engine.py`,
  `ui/pages/find_workspace.py`, new `tests/test_m15_find_job_records.py`. With `test_m1_m2_*` and `test_phase3a_find_reliability`: 31 tests OK.
- **22:35-22:40, NLP-SEARCH, NLP-MEN, NLP-NER (rule-based) and DEF-DOC-CODE** (register rows in 3.2 and 3.3). Files:
  new `services/audio/transcript_mentions.py`, `ui/pages/audio_analysis.py` (backup `backup_m8_mentions_20261128_223518`),
  `services/forensics/document_forensics.py` (backup `backup_m8b_codes_20261128_223626`), new
  `tests/test_m8_transcript_mentions.py`. In a source-only copy, with `test_trace_ai_2_0`, `test_m5_*` and `test_m7_*`: 36 tests,
  35 OK. `test_trace_ai_2_0.test_07` reads the copied real case database, which a source-only copy does not have; it passed in
  the 22:21 full clone.
- **22:40-22:50, documents:** `TRACE_AI_TEST_REPORT.md` and `TRACE_AI_RELEASE_REPORT.md` written. Their final-run sections
  (test report 2a, release report 4 and 6a) wait for `final4`. Security report, user guide, ROXANNE comparison (ASR,
  vocabulary, NER, mention rows) and architecture (FIND jobs) updated.
- **22:40:20, full suite started** on clone `scratchpad/p3c22/final4` (all changes; expected 372 tests). Log:
  `scratchpad/p3c22/suite_final4.log`; background task `barrkkhyn`. Do not start a duplicate.
- **Next exact action:** when `final4` ends, read its counts and skips; run the read-only preservation checks
  (`m0/final_checks.py`, `m0/final_checks2.py m0/baseline.json`, `p3c2fix/fingerprint.py compare m0/baseline.json`,
  `p3c22/verify_stray.py --check`, git status); fill in test report 2a and release report 4 and 6a; add the final
  ledger entry. (Superseded wording:) full suite on a new clone `final4` with every change, then the preservation checks again, then
  `TRACE_AI_TEST_REPORT.md` and `TRACE_AI_RELEASE_REPORT.md`.
- **Superseded next action (kept for the record):** rerun the full suite in a new clone (`make_clone.py final3 new`), then
  the preservation checks (`m0/final_checks.py`, `m0/final_checks2.py m0/baseline.json`,
  `p3c2fix/fingerprint.py compare m0/baseline.json`, `p3c22/verify_stray.py --check`, git
  status), then write `TRACE_AI_TEST_REPORT.md` and `TRACE_AI_RELEASE_REPORT.md`.

### 2026-11-28 22:48: final acceptance checkpoint (Milestones 15-16)

- **Final full suite** (clone `final4`, every change, 22:40:20-22:47:25): **372 tests, 368 passed, 0 failed, 0 errors,
  4 skipped** (missing video files). All 75 tests added this session ran and passed.
- **Preservation, 22:47 (read-only):** all four databases have `integrity_check` ok, 0 foreign-key violations, empty WAL,
  and the same file hash, schema and per-table row hashes as the 15:59 baseline. Schema 19; `log_id` 1975 unchanged and still
  the highest. Protected folders 1754 → 1905: 151 added, all inside this session's backup folders; 0 removed; 0 modified.
  19 manifests verify. `sandbox/` unchanged (175 files). `outputs/quarantine/` and `outputs/find_jobs/` do not exist in the
  real project.
- **Git (22:48):** `main`, HEAD `4a130c5`, nothing committed; 133 status entries (97 at start). The 36 new entries are the
  23 new files and 13 newly modified files; none disappeared.
- **Backups this session:** 15 code backups (`backup_m1m2_*` … `backup_m8b_codes_20261128_223626`), plus
  `backup_session_tools_20261128_224332` (87 files: verification scripts, `m0/baseline.json`, suite logs).
- **Release verdict** (`TRACE_AI_RELEASE_REPORT.md`): not ready for operational forensic use; ready as the single-user local
  demonstration build once the owner reviews and commits the tree and turns XSRF protection on.
- **Milestone summary:** COMPLETE AND VERIFIED 0, 1, 2 (no RAM saving, disclosed); IMPLEMENTED, NOT FULLY VERIFIED 3, 15;
  PARTIAL 5, 6, 7, 9, 10, 11, 12, 13, 14; PARTIAL/BLOCKED 8; NOT IMPLEMENTED (BLOCKED, Q10) 4; COMPLETE for this release 16.
- **XSRF (SEC-XSRF, Q11), still BLOCKED:** the permission classifier denied starting the temporary server and browser, and it
  was not retried without approval. Required: the owner approves one run of `scratchpad/m0/xsrf_check.py` (copy in
  `backup_session_tools_20261128_224332/m0/`). It uses a scratch copy, empty data folders, Streamlit on port 8599 and headless
  Chrome on 9333, stopped afterwards. Then set `enableXsrfProtection = true` in `.streamlit/config.toml`. Alternative: the
  owner sets the flag and uploads one file in a browser.
- **Next exact task** (needs no approval): saved Evidence Graph workspaces (GRF-WS) as per-case JSON files, then an
  accessibility review of the pages (UI-A11Y). Each needs a backup, tests checked against the old code, and a full suite
  on a new clone (`p3c22/make_clone.py <name> new`). Everything else in the register needs a decision, a model, data or
  hardware (release report, section 9).

### 2026-11-28 23:00: GRF-WS saved Evidence Graph views (Milestone 9, second batch)

- New authorization (owner, 22:5x): saved graph workspaces, accessibility review, remaining authorized work in Milestones
  3-15, regression after every meaningful change, then an updated final acceptance report. XSRF: explain the approval and
  wait for it.
- Done: GRF-WS (register row in 3.4). Files: new `services/evidence_graph/workspaces.py`, `ui/pages/evidence_graph.py`
  (backup `backup_m9b_workspaces_20261128_225740`), new `tests/test_m9b_graph_workspaces.py`.
- **Next exact action:** accessibility review (UI-A11Y): static checks of every page (labels, colour-only signals,
  contrast of the theme colours, keyboard reachability of the custom HTML components), fixes where safe, a test, then a
  full suite.

### 2026-11-28 23:10: accessibility review and the Settings crash (Milestone 14, UI)

- UI-A11Y (register row in 3.9): static review, with 5 classes of fix in 14 files (backup `backup_m14c_a11y_20261128_230302`) plus
  one more colour in `ui/views/workstation_view.py` caught by the new test. DEF-SET-01 (register row in 3.8): the Settings
  page crashed for any selected case (backup `backup_m14d_settings_20261128_230434`).
- Tests: `tests/test_m14c_accessibility.py` (6). With `test_m9b_*` and `test_evidence_graph`: 28 OK. On the old code 5 of 6 fail.
- 23:1x: full suite started on clone `p3c22/final5` (log `p3c22/suite_final5.log`).
- **Next exact action:** read the `final5` result. Then continue the remaining authorized work, in order of value:
  (1) a static scan for other undefined names or broken imports across the whole codebase (DEF-SET-01 shows the risk);
  (2) the Media Authenticity page (unreachable, fixed confidences): decide by code inspection whether to wire it in or label it;
  (3) X-JOBS: show CCTV, examination and FIND background jobs in one place; (4) PERF: measure page render times.

### 2026-11-28 23:12: whole-code static scan; invented authenticity score removed (Milestones 5-6)

- pyflakes over `app.py`, `core`, `storage`, `services`, `ui`, `evaluation`, `scripts`, `tools`: no undefined names or other
  real errors after DEF-SET-01; no star imports. Only `ui/pages/media_authenticity.py` is outside the navigation.
- DEF-AUTH-SCORE fixed (register row in 3.2). Files: `services/forensics/authenticity.py`,
  `services/forensics/unified_orchestrator.py`; new `tests/test_m6b_no_authenticity_score.py`.
- **Next exact action:** read the `final5` suite (it predates DEF-AUTH-SCORE, so one more full run follows); then X-JOBS
  (one view of background jobs) and PERF (page render times).

### 2026-11-28 23:12: X-JOBS restart recovery and jobs view (Milestone 13)

- Register row X-JOBS in 3.7. Files: `services/gatekeeper/gatekeeper.py`, `ui/pages/settings.py`; new
  `tests/test_m13_job_recovery.py`. With `test_p2_2_gatekeeper_upload_compatibility` and `test_m14c_*`: 14 OK.
- `final5` (started 23:08) covers GRF-WS, UI-A11Y and DEF-SET-01, but not DEF-AUTH-SCORE or X-JOBS. A full run `final6`
  follows.
- **Next exact action:** when `final5` ends, record it, then start `final6` (every change). Meanwhile PERF: page render
  times with AppTest on a copy with case data.

### 2026-11-28 23:20: full run `final5`; real CUDA out-of-memory check (Milestone 3)

- `final5` (23:08-23:15, GRF-WS + UI-A11Y + DEF-SET-01): **384 tests, 380 OK, 0 failed, 0 errors, 4 skipped** (missing videos).
- M3 (register row FND-C): see the shared-memory finding there. New `tests/test_m3b_real_cuda_oom.py`. With
  `test_m3_gpu_coordinator`: 12 OK, and GPU memory is back at the 523 MiB display baseline.
- 23:2x: `final6` started (every change: also DEF-AUTH-SCORE, X-JOBS, M3 test). Log `p3c22/suite_final6.log`.
- **Next exact action:** when `final6` ends, run `m0/perf_pages.py` in a separate clone (PERF), then the preservation
  checks, then update the test, security and release reports and the ledger.

### 2026-11-28 23:30: `final6`, PERF, DEF-EVAL-01, AUD-VAD/LID, preservation (Milestones 7, 14, 15)

- **`final6`** (23:18:32-23:26:09, every change up to X-JOBS and the M3 test): **391 tests, 387 OK, 0 failed, 0 errors, 4
  skipped** (missing videos). The owner asked at about 23:21 whether it was still running: it was (one test process,
  log growing), so no duplicate was started.
- **PERF** (register row in 3.9), measured in a separate clone `p3c22/perf1` after `final6`, with nothing else running.
- **DEF-EVAL-01** (register row in 3.2), found by that measurement.
- **AUD-VAD, AUD-LID** (register rows in 3.3). Files: new `services/audio/speech_regions.py`, `ui/pages/audio_analysis.py`;
  new `tests/test_m7b_speech_regions.py`. The first test version expected each region to end where the text-to-speech file
  ended, but the voice adds about 0.7 s of trailing silence; the VAD was right and the test was corrected.
- New tests, new code: `test_m15c_*`, `test_m7b_*` and `test_m7_*` 13 OK.
- **Preservation, 23:30 (read-only):** 4 databases: integrity ok, 0 FK violations, empty WAL; file hash, schema and
  every table's row hashes identical to the 15:59 baseline. Schema 19, `log_id` 1975 unchanged and still the highest.
  26 manifests OK. Protected folders 1754 → 1935: 181 added, all in session backup folders; 0 removed; 0 modified.
  `sandbox/` unchanged. `outputs/find_jobs`, `outputs/quarantine` and `outputs/graph_workspaces` do not exist (no app run
  touched the real outputs).
- **Git, 23:30:** HEAD `4a130c5`, nothing committed; 146 entries (97 at start): 49 new, 0 removed.
- 23:29: `final7` started (every change). Log `p3c22/suite_final7.log`.
- **Next exact action:** when `final7` ends, record it in the test and release reports and here. Then the next authorized
  milestone: PRO-LONG, a simulation soak test of PROTECT (Milestone 12): memory and frame rate over a long synthetic stream.

### 2026-11-28 23:40: `final7` (every change)

- **`final7`** (23:31:31-23:39:08): **398 tests, 394 OK, 0 failed, 0 errors, 4 skipped** (missing videos). All 101 tests
  added this session ran, including both real-OOM tests on the GPU. The test report is updated.
- PRO-LONG soak: the first attempt stopped after 9 s because a fresh temporary database needs `init_database()` (as the
  tests do). Fixed in the script and restarted at 23:40 for 600 s in a source-only copy with temporary databases.
- **Next exact action:** when the soak ends, record PRO-LONG from `m0/soak_protect.json`, then rewrite
  `TRACE_AI_RELEASE_REPORT.md` with the evening's work, `final7` and the 23:30 preservation results.

### 2026-11-28 23:51: PRO-LONG simulation soak (Milestone 12)

- Register row PRO-LONG in 3.6: no memory leak, frame-rate drift or queue growth in 10 minutes; recovery after an
  unreadable source works. Not done: physical RTSP cameras, network drops and hours-long runs.
- **Next exact action:** rewrite `TRACE_AI_RELEASE_REPORT.md` (the evening's work, `final7`, soak, 23:30 preservation),
  then continue with the remaining authorized items: R3D-INT/VIS (3D viewer, Milestone 11), X-EVID (Milestone 13).

### 2026-11-28 23:56: release report rewritten; every page checked with the real data

- `TRACE_AI_RELEASE_REPORT.md` rewritten (supersedes 22:48): milestones, `final7` 398/394/0/0/4, 23:30 preservation,
  32 new and 46 changed files, 22 code backups, the XSRF approval wording, the readiness table.
- After DEF-EVAL-01, in a fresh copy of the real data (`p3c22/perf2`, current code): every page for each of the 5
  investigations and with none selected (144 renders, `m0/pages_all_cases.py`): **0 errors**. Page timing repeated:
  app start 5.46 s; PROTECT 6.88 s cold / 1.53 s warm; others as before.
- Second tools copy: `backup_session_tools_20261128_235556` (125 files, including the measurement scripts and JSON).
- **Next exact action:** turn the all-pages check into a regression test that runs on a copy of the real databases
  and outputs, so a crash like DEF-EVAL-01 is caught by the suite. Then Milestone 11 (3D viewer keyboard access).

### 2026-11-29 00:05: real-data page regression test; 3D viewer keyboard access (Milestones 15, 11)

- New `tests/test_m15d_all_pages_real_data.py`: every page for every investigation in a copy of the real databases and
  stored evaluation results (`isolate_real_database` plus a copy of `outputs/evaluation`; the results reader is pointed
  at the copy). 1 test, 144 renders, about 110 s. OK on the current code; with the old Evaluation code it fails for all
  6 contexts with `KeyError: 'suite'`, so the suite now catches crashes that only real data triggers (closes the gap
  shown by DEF-EVAL-01).
- R3D keyboard access (register row R3D-INT in 3.5). Files: `ui/components_3d/forensic_viewer.py`; new
  `tests/test_m11_viewer_keyboard.py`.
- `final8` (clone 00:00:37) includes `test_m15d` but not the viewer change; `final9` follows it.
- **Next exact action:** record `final8`; run `final9` (every change); update the test and release reports; then
  X-EVID (Milestone 13): a read-only "evidence identity" view that shows every derived record (observations, examinations,
  speech regions, transcripts, graph nodes) of one original file by its SHA-256.

### 2026-11-29 00:25: `final8`; X-EVID identity view (Milestone 13)

- **`final8`** (00:02:14-00:14:48, real-data page test included, viewer keyboard change not included): **399 tests, 395 OK,
  0 failed, 0 errors, 4 skipped**; 737 s (the real-data page test takes about 110 s).
- X-EVID (register row in 3.7). Files: `ui/case_scope.py`, `ui/pages/repository.py`; new
  `tests/test_m13b_evidence_identity.py`. A first patch attempt stopped half-way: `case_scope.py` was patched, while the
  page patch was refused before writing because its anchor occurred twice. The page was then patched with unique
  anchors; one `evidence_identity` function was checked. With `test_phase3c22_isolation`: 52 OK.
- 00:2x: `final9` started (every change). Log `p3c22/suite_final9.log`.
- **Next exact action:** when `final9` ends, update the test and release reports and this ledger, re-run the
  preservation checks, then the remaining authorized items (GRF-TMP temporal graph view, AV-SYNC).

### 2026-11-29 00:45: `final9`, preservation, reports (checkpoint)

- **`final9`** (00:27:21-00:39:42, every change): **407 tests, 403 OK, 0 failed, 0 errors, 4 skipped** (missing videos).
  110 tests were added this session; all pass.
- **Preservation, 00:36 (read-only):** 4 databases: integrity ok, 0 FK violations, empty WAL, file hash, schema and all
  per-table row hashes identical to the 15:59 baseline; schema 19; `log_id` 1975 unchanged and still the highest. 29
  manifests OK. Protected folders 1754 → 2067: 313 added, all in session backup folders (code backups and the tools copies
  `backup_session_tools_20261128_224332` and `backup_session_tools_20261128_235556`); 0 removed; 0 modified. `sandbox/`
  unchanged. No runtime folder exists in the real `outputs/`.
- **Git, 00:36:** HEAD `4a130c5`, nothing committed; 150 entries (97 at start): 53 new (35 new files, 18 newly modified),
  0 removed.
- Test, release, user, security, benchmark, ROXANNE and architecture documents updated. Release verdict unchanged: demo
  build only; XSRF needs the owner's approval (exact wording in release report section 9).
- **Next exact action:** GRF-TMP (Milestone 9): a time-sliced view of the case graph (relationships active in a chosen
  window, already partly possible with the time filter) and its test. After that, AV-SYNC (Milestone 10): speech regions
  next to the same recording's CCTV detections on one time axis.

### 2026-11-29 00:50: GRF-TMP "Over time" (Milestone 9, third batch)

- Register row GRF-TMP in 3.4. Files: `services/evidence_graph/analysis.py`, `ui/pages/evidence_graph.py`; new
  `tests/test_m9c_graph_over_time.py`. With the graph suites: 30 OK. The first patch attempt failed before writing (a
  quoting error in the patch script); the backup holds the unchanged originals.
- 00:5x: `final10` started (every change). Log `p3c22/suite_final10.log`.
- **Next exact action:** when `final10` ends, record it in the test and release reports and here. Then AV-SYNC
  (Milestone 10): speech regions and CCTV detections of the same recording on one time axis.

### 2026-11-29 01:00: `final10`, preservation, reports (checkpoint)

- **`final10`** (00:45:04-00:55:55, every change): **410 tests, 406 OK, 0 failed, 0 errors, 4 skipped** (missing videos).
  113 tests were added this session.
- **Preservation, 00:56 (read-only):** 4 databases: integrity ok, 0 FK violations, empty WAL, file hash, schema and row
  hashes identical to the 15:59 baseline; schema 19; `log_id` 1975 the highest and unchanged. 30 manifests OK.
  Protected folders 1754 → 2070: 316 added, all in session backup folders; 0 removed; 0 modified.
- **Git, 00:56:** HEAD `4a130c5`, nothing committed; 151 entries (97 at start): 54 new, 0 removed.
- Test and release reports updated (release verdict unchanged).
- **Next exact action:** AV-SYNC (Milestone 10): show a recording's speech regions next to its CCTV detections on one
  time axis (Incident reconstruction or CCTV page), with a known-answer test. Then GRF verification on a large case
  (needs data), PRO RTSP (needs hardware), and the approval-gated items in release report section 9.

### 2026-11-29 01:05: AV-SYNC co-occurrence on one clock (Milestone 10)

- Register row AV-SYNC in 3.3. Files: `services/audio/speech_regions.py`, `ui/pages/audio_analysis.py`; new
  `tests/test_m10_av_sync.py`. With `test_m7b_*` and `test_m8_*`: 13 OK.
- 01:0x: `final11` started (every change). Log `p3c22/suite_final11.log`.
- **Next exact action:** when `final11` ends, record it in the test and release reports and here. Remaining authorized
  items need data or hardware (large real case, labelled footage, RTSP cameras) or an approval (release report section 9).

### 2026-11-29 01:15: `final11`, preservation, reports (checkpoint)

- **`final11`** (01:00:38-01:12:09, every change): **412 tests, 408 OK, 0 failed, 0 errors, 4 skipped** (missing videos).
  115 tests were added this session.
- **Preservation, 01:12 (read-only):** 4 databases: integrity ok, 0 FK violations, empty WAL; file hash, schema and row
  hashes identical to the 15:59 baseline (4/4); `log_id` 1975 the highest and unchanged; 31 manifests OK; protected
  folders 1754 → 2073 (319 added, all in session backup folders; 0 removed; 0 modified).
- **Git, 01:12:** HEAD `4a130c5`, nothing committed; 152 entries (97 at start): 55 new, 0 removed.
- Test and release reports updated. Release verdict unchanged.
- **Next exact action (needs no approval):** none of the remaining register items can be finished with the data,
  models and hardware available: FIND accuracy (labelled footage), large-case graph verification (a large case), RTSP
  (cameras), NER and diarization (model installs, Q10), XSRF (approval, Q11), RTSP encryption and nullable confidence
  (migrations). Checked 01:15: no page reads the case from the raw session value for data any more (the remaining
  uses set the selection, or show "Selected investigation not found" in the header). Possible further work without
  approval: more static accessibility checks of generated HTML. Otherwise the programme waits for the owner's decisions
  in release report section 9.

### 2026-11-29 01:30: XSRF protection verified and enabled (owner-approved, Milestone 14)

- Owner approval received for one isolated browser check. The script was read in full first and improved: it now enters
  the FIND HOME environment, opens the video uploader, records the upload network responses, binds the server to
  localhost, and stops Chrome (DevTools `Browser.close`) and Streamlit (Ctrl+Break) gracefully, with `taskkill` only as
  a fallback. It confirms that neither process is left and that no port is listening.
- The first run showed protection active (cookie set, 403 without the token) but no browser upload: the automation had
  used the uploader before opening its expander. With diagnostics, a control run with XSRF **off** and a run with XSRF
  **on** both uploaded and registered the video (204). Without the token the response was 400 with XSRF off and 403 with
  it on.
- **Enabled** in the real `.streamlit/config.toml` (one line; backup `backup_sec_xsrf_20261129_012253`). A browser workflow
  check on a scratch copy of the real tree then passed (see SEC-XSRF).
- Process check afterwards: no Chrome, no Streamlit and no listener on 8599/9333. A WebView2 process matched only by
  coincidence (the digits 8599 in a handle number; started at 22:15, before the checks).
- Tests: upload, intake, quarantine, gatekeeper, evidence integrity, case isolation and evidence identity suites: 88 OK.
  AppTest does not exercise the HTTP layer, so the browser checks are the evidence for XSRF itself.
- `final12` (full suite with XSRF on) started 01:2x.
- **Next exact action:** record `final12`; update the test and release reports; preservation check.

## PAUSE CHECKPOINT, 2026-11-29 01:45 (owner asked to stop for the day)

**State: safe and reproducible.** No implementation, test or background task is running or pending. Nothing committed.

**Completed and verified since the 22:16 resumption** (each with tests that fail on the old code, unless a new function,
and a full suite afterwards):
- Fixed: review page cross-case exposure; 8 unsupported UI claims; the Settings crash for every case (DEF-SET-01); the
  Evaluation crash on the real data (DEF-EVAL-01); interrupted jobs blocking re-runs (X-JOBS); an invented authenticity
  score (DEF-AUTH-SCORE); ordinary words read as document codes (DEF-DOC-CODE); a night-only test failure.
- New: FIND job records (INTERRUPTED after a restart), transcript search and mentions, saved graph views, accessibility
  fixes (contrast, motion, colour-only status, text alternatives, 3D viewer keyboard), speech regions and per-region
  language, the Background jobs view, the evidence identity view, the "Over time" graph tab, AV-SYNC co-occurrence, and a
  real-data all-pages regression test.
- Measured: page render times, a 10-minute PROTECT soak, a real PyTorch OOM (and the finding that this driver spills
  oversized CUDA allocations into system memory).
- **XSRF (owner-approved, 01:18-01:24):** browser checks on scratch copies (localhost:8599, headless Chrome on 9333 with
  a temporary profile, empty data folders). With XSRF on: cookie set, browser upload accepted (204) and registered,
  upload without the token refused (403); the XSRF-off control gives 400. With the real config copied: case creation and
  selection, CCTV upload into the selected case, its forensic examination (COMPLETED, NO_ANOMALY) and switching back
  work. Both processes stopped gracefully. **Enabled** in `.streamlit/config.toml` (backup
  `backup_sec_xsrf_20261129_012253`).
- **88 related tests with XSRF on** (uploads, quarantine, gatekeeper uploads, evidence integrity, case isolation 3C.2.2
  and 3C.2.3, evidence identity): 88 OK.
- **`final12`** (01:31:26-01:43:02, XSRF on, every change): **412 tests, 408 OK, 0 failed, 0 errors, 4 skipped** (missing
  video files).

**Checks at the pause (01:43-01:45, read-only):**
- No `chrome.exe`; no Streamlit, unittest or xsrf Python process; no listener on 8599 or 9333.
- Real config: `enableXsrfProtection = true` (the only change since 01:12). No other configuration change.
- 4 databases: integrity ok, 0 FK violations, empty WAL; file hash, schema and row hashes identical to the 2026-11-28 15:59
  baseline (4/4); schema 19; `log_id` 1975 the highest and unchanged; 5 investigations, 11 sources, 30 observations.
- 32 backup manifests OK. Protected folders 1754 → 2075 files: 321 added, all in session backup folders; 0 removed; 0
  modified. `sandbox/` unchanged.
- Git: branch `main`, HEAD `4a130c5`, nothing committed; 153 status entries (97 at session start): 56 new (37 new files,
  19 newly modified), 0 removed. History untouched.

**Modified files (session total):** 37 new (5 services, 23 tests, 9 documents); 49 changed (17 services, 27 UI, 3 tests,
`README.md`, `.streamlit/config.toml`). The full list is in `TRACE_AI_RELEASE_REPORT.md` section 7. Backups: 25 code and
config backups, plus 3 tools copies (`backup_session_tools_20261128_224332`, `..._20261128_235556`, `..._20261129_014351`;
the last holds the final XSRF scripts and logs).

**Outstanding issues (none blocks the demo build):**
- Needs an owner decision or approval: commits (Q8); model installs for NER, diarization and open-vocabulary FIND (Q10);
  face, speaker, accent and authorship features (Q1-Q4, prohibited by D8); RTSP password encryption and nullable document
  confidence (migrations); gatekeeper fallback to the HQ case; `sandbox/` deletion (Q9); 3D labels and gatekeeper state
  names (Q5, Q6).
- Needs data or hardware: FIND accuracy (labelled footage); a large-case graph check; physical RTSP cameras and
  multi-hour soak runs; WER and VAD accuracy on real speech.
- Known limits: no screen-reader test; two console 404s for a page resource (seen with XSRF on and off, not
  investigated); PROTECT first load takes about 7 s.

**Exact next action tomorrow:**
1. Read this checkpoint and `TRACE_AI_RELEASE_REPORT.md` section 9.
2. Check the state (read-only):
   `cd <REPO_ROOT>; git rev-parse --short HEAD; git status --porcelain | Measure-Object -Line`
   Expected: `4a130c5` and 153 lines. Also confirm `enableXsrfProtection = true` in `.streamlit/config.toml`.
3. If the scratch folder is gone, restore the tools from `backup_session_tools_20261129_014351` (copy `m0/`, `p3c22/`
   and `p3c2fix/` back under a scratch folder).
4. Then choose one: (a) review the working tree and authorize commits (Q8); (b) approve a model evaluation (Q10);
   (c) investigate the two console 404s on the FIND page (needs another browser run, which needs your approval); or
   (d) continue the static accessibility review. Without a decision, the next authorized task is (d).

## DEVELOPMENT SESSION 2026-11-29 (resumed 09:38, development-first mode)

- **Recovery (09:38):** branch `main`, HEAD `4a130c5`, 153 status entries, `enableXsrfProtection = true`, scratch tools
  present, no TRACE-AI process running. Matches the 01:45 checkpoint.
- **FND-OCC, track continuity (FIND)**: implemented, integrated (results page, FIND graph), target-tested (5 tests; 23
  with the FIND suites). Files: new `services/find/track_continuity.py`, `services/find/finder_engine.py`,
  `ui/pages/find_workspace.py`, new `tests/test_fnd_occ_track_continuity.py`.
- **Next exact task:** FND-LONG, long-video efficiency: motion-gated frame sampling in FIND (analyse sampled frames only
  when the scene changed, plus a periodic keyframe so stationary objects are still found), with a known-answer test.
- **FND-LONG, motion-gated sampling (FIND)**: implemented, integrated (engine, background job, FIND page), target-tested
  (5 tests) and measured on real footage (2.5x faster; last seen identical; first seen 0.17 s later). Files: new
  `services/find/motion_gate.py`, `services/find/finder_engine.py`, `ui/pages/find_workspace.py`, new
  `tests/test_fnd_long_motion_gate.py`.
- **Test hygiene:** `test_phase3a_find_reliability.test_11` seeded five fake jobs into the shared FIND registry and never
  removed them (SM-3 stayed QUEUED), so `test_m1_m2`'s bound check failed whenever phase3a ran first. It never showed in
  the full suite only because of alphabetical order. Added a cleanup; assertions unchanged. Backup
  `backup_test_hygiene_20261129_094823`. The FIND suites in the failing order: 37 OK.
- **Environment incident (09:45):** the session scratchpad (temporary tools folder) was deleted from outside while work
  was in progress. No project file, data or backup was affected. The tools were restored from
  `backup_session_tools_20261129_014351`, and `p3c22/backup_name.txt` (used only for old-code clones) was recreated.
- **Next exact task:** INVESTIGATE: explicit "submit for forensic examination" for evidence already in a case (re-run on
  demand, with the result tied to the source and custody), after checking what the Forensic integrity page offers.
- **DF-COC, custody seals (INVESTIGATE, Digital Forensics)**: implemented, integrated (custody tab, PDF report),
  target-tested (5 tests; 16 with the integrity and report suites). Files: new `services/forensics/custody_seal.py`,
  `ui/pages/forensic_integrity.py`, `services/reports/report_generator.py`, new `tests/test_df_coc_custody_seal.py`.
- **Next exact task:** AUDIO: speech quality per speech region (SNR from the region and the recording's silences,
  clipping), shown next to each region (AUD-SQ). Then connect audio findings (speech regions, mentions) to the
  Evidence Graph.
- **AUD-SQ, speech quality per region (AUDIO)**: implemented, integrated (Audio page), target-tested (4 tests; 11 with
  the speech suites). Files: `services/audio/speech_regions.py`, `ui/pages/audio_analysis.py`, new
  `tests/test_aud_sq_speech_quality.py`.
- **Next exact task:** connect audio findings to the Evidence Graph: transcript mentions (dates, times, codes,
  vocabulary terms) as graph entities linked to the transcript segments that mention them, with provenance.
- **GRF-ENT / NLP-MEN, audio findings in the Evidence Graph**: implemented, integrated (graph engine, both viewers, the
  type filter), target-tested (4 tests; 40 with graph suites) and checked on a copy of the real data (all pages OK). Files:
  `services/evidence_graph/schema.py`, `services/evidence_graph/engine.py`, `ui/components_graph/cytoscape_viewer.py`, new
  `tests/test_grf_spoken_terms.py`.
- **Next exact task:** X-TIME / AV-SYNC across independent devices: estimate the time offset between a separate audio
  recording and a CCTV file's sound by cross-correlating their loudness envelopes, with an uncertainty and a quality
  measure; propose it to the investigator (never applied automatically).
- **X-TIME / AV-SYNC, alignment by sound across devices**: implemented, integrated (Settings, timebase via the accepted
  start time, audit), target-tested (5 tests; 130 with every start-time/timebase test). A false-positive flaw and a
  start-time truncation were found and fixed during the work. Files: new `services/audio/av_alignment.py`,
  `ui/pages/settings.py`, `storage/db_manager.py` (one function), new `tests/test_xtime_av_alignment.py`.
- **Next exact task:** Hybrid 3D: link reconstructed elements back to their evidence in the viewer's inspector, and
  check that every element shows its epistemic class (R3D-CLS, DEF-EI-02 / KI-08 per the register).
- **R3D-CLS / KI-08 re-verification (3D)**: no code change needed; 3 new tests prove the current behaviour.
- **Next exact task:** cross-module FIND → INVESTIGATE: import FIND footage and a search's sightings into a selected
  investigation with the same SHA-256, a custody event naming the FIND search, and no invented data (FND-GRF / X-EVID).
- **FIND → INVESTIGATE import (cross-module, X-EVID)**: implemented, integrated (FIND page, case evidence, custody,
  examination, graph through observations), target-tested (5 tests; 54 with the FIND, intake and identity suites).
  Files: new `services/find/find_import.py`, `ui/pages/find_workspace.py`, new `tests/test_find_import.py`.
- **Checkpoint 10:16:** today so far: FND-OCC, FND-LONG (2.5x on real footage), DF-COC seals, AUD-SQ, spoken terms in
  the graph, X-TIME alignment by sound (two defects found and fixed while building), R3D-CLS re-verified, FIND →
  INVESTIGATE import, one test-hygiene fix. No full regression run yet today (targeted suites only, as directed).
- **Next exact task:** PROTECT → Evidence Graph / incident management: check how imported PROTECT alerts appear in the
  case graph and give an incident (grouped alerts) a traceable link to the evidence it came from.
- **PROTECT → INVESTIGATE import hardened (cross-module, custody)**: the import now records a chain-of-custody event
  `IMPORTED_FROM_PROTECT` for the snapshot (and clip) with its SHA-256 and the alert's incident ID; the observation
  text names the incident; a failed observation save is reported in the result and the audit entry instead of being
  swallowed at debug level; the review-history and acknowledgement operator is "Self-declared operator (not
  authenticated)" instead of the made-up `SEC-OPERATOR-CURRENT` / "Security Operator" (C1/C3). The shared defaults in
  `db_manager` still use the old placeholder (not changed here; noted). Files: `services/protect/protect_engine.py`,
  `ui/pages/protect_workspace.py`, new `tests/test_pro_import_custody.py` (2 tests); with the PROTECT suites 29 OK.
  Backup `backup_pro_import_20261129_101802`.
- **Next exact task:** AUD-BATCH: transcribe all recordings of a case as one background job (progress, cancel,
  restart-safe status, audit), from the Audio page.
- **AUD-BATCH (AUDIO)**: implemented, integrated (Audio page), target-tested (4 tests; 23 with the audio suites). Files:
  new `services/audio/batch_transcription.py`, `ui/pages/audio_analysis.py`, new `tests/test_aud_batch_transcription.py`.
- 10:2x: a full regression run (`final13`) started in the background, justified by today's cross-module changes (FIND
  engine, graph builder, `db_manager.update_source_metadata`, PROTECT import, several pages).
- **Next exact task:** while it runs, NLP-TOP (rule-based topic terms per case from transcripts: frequent content words
  and phrases, with segments), shown on the Audio page as leads.
- **NLP-TOP first step (AUDIO)**: implemented, integrated (Audio page), target-tested (3 tests; 13 with the audio page
  suites). Files: new `services/audio/transcript_topics.py`, `ui/pages/audio_analysis.py`, new `tests/test_nlp_top_terms.py`.
- **Next exact task:** GRF-BIDI / X-FLOW: "Open in the Evidence Graph" from a Repository evidence record (focus on its
  node) and "Open the evidence record" from the graph's selected item.
- **GRF-BIDI / X-FLOW navigation**: implemented, integrated (Repository and Evidence Graph pages), target-tested (3 tests;
  38 with the graph and repository suites). Files: `ui/pages/repository.py`, `ui/pages/evidence_graph.py`, new
  `tests/test_x_flow_navigation.py`.
- **Next exact task:** record the `final13` result when it ends, then the model evaluation document (FIND
  open-vocabulary, re-ID, diarization, NER), as the directive asks before any model install.
- **Model evaluation plan written** (`TRACE_AI_MODEL_EVALUATION.md`): candidates for open-vocabulary FIND, diarization,
  ASR upgrade and NER, with licences, 4 GB GPU fit, privacy and the measurement protocol; decisions requested. No figures
  quoted from memory, nothing installed.
- **DB-RI, read-only cross-database reference check**: implemented, integrated (Settings), target-tested (4 tests), run
  on the real data read-only (1 447 dangling references found; decision needed before any cleanup). Files: new
  `storage/cross_db_integrity.py`, `ui/pages/settings.py`, new `tests/test_db_ri_cross_references.py`.
- **Decision needed (new):** what to do with the 1 447 dangling references in the auxiliary databases (keep as history /
  archive them to a separate file / delete). No action taken.
- **Next exact task:** record `final13`; then X-JOBS: cancel a forensic examination that is still queued.
- **`final13` full regression (fresh data clone, XSRF on): 454 tests, 450 OK, 0 failed, 0 errors, 4 skipped** (10:23:20 to
  10:34:25, 648.8 s). It covers every change up to AUD-BATCH. Not included: NLP-TOP's page edit, GRF-BIDI, DB-RI and
  X-JOBS cancel (target-tested separately; to be included in the next milestone-boundary run).
- **X-JOBS: cancel a queued forensic examination (FORENSICS / JOBS)**: implemented, integrated (Settings > background
  jobs; status lines on evidence and FIND footage), target-tested.
  - Store: `forensic_store.claim_for_run` (QUEUED -> RUNNING) and `cancel_if_queued` (QUEUED -> CANCELLED). Each is one
    guarded UPDATE, so a cancel and a worker start can never both succeed. A running or finished examination is never
    touched.
  - Engine: `examination.FINISHED_STATES` (COMPLETED, FAILED, CANCELLED). `_execute` claims the job first and returns
    without running if it was cancelled. `cancel_queued(exam_id, actor, reason)` writes an audit entry and a custody
    event `EXAM_CANCELLED` (with the intake SHA-256) in the source's case. `wait_for` treats CANCELLED as finished.
  - UI:
    - Settings offers "Cancel this examination" only for this case's queued examinations, with an ownership check.
    - A cancelled examination is labelled "Cancelled before it started" and is never shown as an assessment. The
      evidence and FIND status lines offer "Examine now" instead.
    - The original file is not touched.
  - Files: `storage/forensic_store.py`, `services/forensics/examination.py`, `ui/views/forensic_check_view.py`,
    `ui/pages/settings.py`, `ui/pages/find_workspace.py`, new `tests/test_xjobs_cancel_queued_exam.py` (5 tests).
  - Backups: `backup_xjobs_20261129_103346` and `backup_xjobs_ui_20261129_103905`.
  - Targeted tests:
    - 29 OK (cancel tests, `test_m13_job_recovery`, `test_forensics_core`, the phase3b integrity suites,
      `test_df_coc_custody_seal`);
    - then 24 OK (cancel tests, `test_phase3a_find_reliability`, `test_find_import`).
  - Limitation: only queued examinations can be cancelled. Stopping a running one mid-test is not offered, because a
    half-finished examination would leave partial results.
- **Next exact task:** R3D-DEF KI-14 (a stable reconstruction identity without a schema migration), else the R3D-INT
  comparison view.
- **R3D-DEF KI-14, durable reconstruction reference (HYBRID 3D)**: implemented, integrated (Evidence 3D page),
  target-tested. No schema change.
  - New `services/reconstruction/reconstruction_registry.py`.
    - The stable reference `R3D-<hash of case and recordings>` does not change with title, quality, review decisions,
      calibration or tracker runs.
    - Each compiled scene is a numbered version: content ID, spec hash, GLB SHA-256 at compile time, title, quality,
      recordings, and the self-declared recorder.
    - Versions are appended to `<outputs>/reconstruction_registry/<case>.jsonl`, never rewritten, one audit entry per
      new version.
    - The same content recompiled into a different file is recorded as a new version, never a silent swap.
    - `check_files` reports MATCHES, CHANGED or MISSING for the GLB on disk.
    - `resolve(case, ref, version)` returns the latest or a given version.
  - Page:
    - A compile records the version automatically.
    - The selector shows `R3D-… vN`.
    - The file check is shown (a warning when changed or missing), with a version history table.
    - Older scenes get a "Record a durable reference" button. Nothing is registered just by viewing.
  - Files: new `services/reconstruction/reconstruction_registry.py`, `ui/views/reconstruction_3d_view.py`, new
    `tests/test_r3d_def_durable_reference.py` (5 tests). Backup `backup_r3d_registry_20261129_104410`.
  - Targeted tests:
    - 5 OK;
    - 3D, reconstruction, report and phase3c22 isolation suites: 80 run, 79 OK, 1 failure caused by the test
      environment (the source-only clone lacked the git-ignored `outputs/blender_assets`; it passed in `final13`).
      The clone script now copies those assets; re-run 19/19 OK.
  - Still open in KI-14: detected scene objects have no graph node or evidence record. Linking a reconstruction to the
    graph must keep it non-evidential (AGENTS.md: never treat 3D schematics as evidence).
- **Next exact task:** FIND KI-21 (synonym substitution returns fallback classes), if still open; otherwise the R3D-INT
  comparison view.
- FIND KI-21 checked: already fixed and verified earlier (FND-MAP, `test_phase3a` 04 and 06). No work needed.
- **R3D-INT, reconstruction comparison (HYBRID 3D)**: implemented, integrated (Evidence 3D page, "Compare with another
  reconstruction of this case"), target-tested.
  - New `services/reconstruction/spec_compare.py`, `compare_specs(a, b)`. It reports:
    - title, quality, time basis, duration and generation time;
    - recordings only in A or only in B;
    - per camera: calibration method and RMS, and whether the start time is verified;
    - the dense tracker run used per recording;
    - entities by camera-specific `<source>:<track>` ID (only in A, only in B, changed, same), with sample counts, seen
      span, visible segments, evidence, approved and rejected samples, and position basis;
    - scene objects;
    - cross-camera link review and band changes.
  - It does not say which scene is right and does not compare floor positions (schematic floors are not metric).
  - Page:
    - The second scene can only be chosen from this case's compiled scenes.
    - Unchanged entities are hidden unless asked for.
    - An optional side-by-side view of both scenes; it loads both GLBs, so it is off by default.
    - Mixed-type header columns are shown as text, which avoids Streamlit's Arrow fallback.
  - Files: new `services/reconstruction/spec_compare.py`, `ui/views/reconstruction_3d_view.py`, new
    `tests/test_r3d_int_compare.py` (3 tests). Backup `backup_r3d_compare_20261129_105158`.
  - Targeted tests:
    - 8 OK (comparison plus durable-reference tests);
    - 84 OK with `test_reconstruction_3d` (real Blender compiles), `test_r3d_cls_provenance`,
      `test_reconstruction_and_reports`, `test_forensics_2_0_and_3d`, `test_phase3c22_isolation` and
      `test_m11_viewer_keyboard`.
  - Not done: a browser check of the side-by-side view (two WebGL viewers on one page).
- **Next exact task:** X-JOBS for CCTV analysis: check whether long video analysis runs as a cancellable background
  job; if not, add a cancel to its existing job path (no new framework unless needed).
- **X-JOBS for CCTV analysis (INVESTIGATE video)**: implemented, integrated (CCTV analysis page), target-tested.
  - Found:
    - Detection ran inside the page script, so the page was blocked for the whole run, leaving it stopped the work,
      and there was no cancel.
    - The detector opened `<source>_annotated.mp4` at the start of a run, so any stopped or failed run replaced the
      last complete annotated video with a partial one. The page then listed the partial file as a result.
  - Detector (`services/detection/yolo_detector.py`): the annotated video is written to
    `<source>_annotated.partial.mp4` and moved into place (`os.replace`) only after a complete pass. A partial file is
    never listed (`*_annotated.mp4` does not match it). It is kept, not deleted. All callers use the returned path or
    that glob.
  - New `services/detection/cctv_jobs.py`.
    - Single worker. Each job captures the case, recordings, settings and database path when it is submitted.
    - It re-checks case ownership before and after each recording, and saves, marks and audits each recording as the
      page does (the audit names the job).
    - Cancel takes effect within about 30 frames, even mid-recording. A recording cancelled part-way saves no
      observations; recordings finished before the cancel keep theirs.
    - Only the job's own case can cancel it. Recordings of another case are refused, and so is a recording already
      queued or running.
    - Status files in `<outputs>/cctv_analysis_jobs/` survive a restart, and a job left by a stopped server is shown as
      INTERRUPTED. Status files are never deleted.
  - Page: "Run in the background" next to the existing button (kept for compatibility; its help text now says leaving
    the page stops it), plus a job list with progress, per-recording outcome, Cancel and Refresh.
  - Files: new `services/detection/cctv_jobs.py`, `services/detection/yolo_detector.py`, `ui/pages/cctv_analysis.py`,
    new `tests/test_xjobs_cctv_background.py` (6 tests, one a real YOLO pass on a synthetic clip proving the partial
    file never replaces the complete video). Backup `backup_cctv_jobs_20261129_105906`.
  - Targeted tests:
    - 6 OK;
    - with `test_phase3c2_scoping`, `test_m3_gpu_coordinator`, `test_forensics_2_0_and_3d`, `test_master_upgrade` and
      `test_platform_expansion`: 77 run, 63 OK, 12 skipped, 2 not passing.
    - Both of those 2 (`test_platform_expansion` 08 and 12) need the copied real database, which the source-only clone
      does not have. Both passed in `final13`, and neither touches the changed code. To be confirmed in the next full
      data-clone run.
  - Limitation: a cancelled recording's evidence keyframe images already written stay on disk (no observation
    references them; a later run of the same recording overwrites them).
- **Next exact task:** full regression on a fresh data clone (`final14`), now justified by the detector and CCTV page
  change plus today's untested-in-full items (NLP-TOP page, GRF-BIDI, DB-RI, X-JOBS cancel, KI-14, R3D-INT). While it
  runs, PRO-RTSP robustness review (no hardware).
- 11:00: `final14` full regression started in the background (fresh data clone). Its clone includes everything up to the
  CCTV background jobs, not the PRO-RTSP changes below.
- **PRO-RTSP robustness, no hardware (PROTECT)**: implemented, integrated (PROTECT live RTSP panel), target-tested.
  - Defects found and fixed:
    1. `test_camera_connection(timeout_sec)` ignored its timeout. A plain `cv2.VideoCapture(url)` can wait a long time
       on an unreachable camera and block the page. New `open_stream()` opens network URLs with the FFmpeg backend and
       bounded open and read timeouts (`CAP_PROP_OPEN_TIMEOUT_MSEC`, `CAP_PROP_READ_TIMEOUT_MSEC`); files open as
       before. It is used by the connection test and the live pass.
    2. `mask_rtsp_credentials` leaked part of a password containing `@` (it stopped at the first `@`) and did not mask
       query-string secrets (`password=`, `pwd=`, `token=`, ...). It now masks everything up to the last `@` and those
       parameters. An error message returned by the connection test is masked too.
    3. The RTSP panel prefilled "Test Alternate RTSP Stream URL" with the raw stored URL, so the camera password was
       displayed. It now shows the masked URL. `unmask_with_stored` uses the stored URL only when the masked text
       comes back unchanged; a changed host never receives the stored password.
    4. Every pass on a disconnected camera wrote a new `[SYSTEM HEALTH]` alert, flooding the alert centre. The record
       is now written once per outage, on the transition to disconnected. A pass after reconnection resets it.
    5. A live network stream that stopped part-way ended the pass silently. It is now `STREAM_INTERRUPTED`, marks the
       camera disconnected and writes one health record. A file that ends early is not an interruption.
  - Passes now return `status` (`OK`, `STREAM_DISCONNECTED`, `STREAM_INTERRUPTED`) and `health_alert`. The page reports
    the outcome honestly, and it survives the rerun: before, it said "Sweep complete" even for an unreachable stream.
    Health records stay INFORMATIONAL, rule `SYS-CONN`, with the URL masked; a disconnection is never a security
    alert.
  - Files: `services/protect/protect_engine.py`, `ui/pages/protect_workspace.py`, new
    `tests/test_pro_rtsp_robustness.py` (10 tests). The one real connection attempt goes to a closed port on
    127.0.0.1 and fails within the timeout; no external network is used. Backup `backup_pro_rtsp_20261129_110734`.
  - Targeted tests: 10 OK; all PROTECT suites plus `test_closure_acceptance`: 42 OK.
  - Still NOT EXECUTED: a physical RTSP camera test. Stored RTSP URLs remain unencrypted in the database (owner
    decision pending).
- **GRF-SCALE (KI-19) completed (2026-11-29):**
  - Completed `services/evidence_graph/analysis.py` (`link_proposals` 2-hop candidate enumeration + `_evidential` + `_memo`; `isolated_evidence` reusing `_evidential`), `ui/pages/evidence_graph.py` & `ui/pages/dashboard.py` (`A.centrality_basis()` disclosure caption under Key Evidence), and `tests/test_m9_graph_metrics.py` (`test_grf_scale_unweighted_louvain_memoisation_and_sampled_basis`).
  - Targeted tests: `tests.test_m9_graph_metrics`, `tests.test_m9b_graph_workspaces`, `tests.test_m9c_graph_over_time`, `tests.test_evidence_graph` — **31 OK** (run with `BypassSandbox: true` for Streamlit `AppTest`). Backup `backup_grf_scale_20261129_111247`.

- **2026-11-29 — Antigravity Skills & Capabilities Setup (Stage 21):**
  - Audited 13 built-in Antigravity skills (`agy-customizations`, `antigravity-guide`, `run-workflow`, `generative_ui`, `mcp-app-development`, etc.), 12 existing workspace skills in `.agents/skills/`, and plugin/MCP state (`list_plugin_accounts`: no external plugin sign-ins; `search_marketplace`: no external skills installed).
  - Mapped all 12 technical skill categories (Python/engineering, AI/ML/CV, Video intelligence, Digital forensics, Audio intelligence, Evidence Graph, 3D reconstruction, Web UI/Streamlit, Database/backend, Security engineering, Testing/QA, Docs/release) to existing skills, identifying Categories 8 (Streamlit Web UI) and 10 (Security & Worker Isolation) as the single gap.
  - Created `.agents/skills/trace-ai-web-ui-and-security/SKILL.md` (no duplication of existing 12 skills).
  - Active FIND status entering next work: Phase 3.3C.2A (Stage A background worker) and Phase 3.3C.2B (Stage B live progress & cooperative cancellation) implemented and verified (`70` tests in `test_phase3a_find_reliability` + 5 neighboring suites: `66` passed, `4` skipped, `0` failed); Stage C (streaming upload) and Stage D (shared GPU lock) pending authorization.

## SESSION 2026-11-29 afternoon (Claude Code, resumed 14:53 under the "Master ka master" directive)
- **State recovered.**
  - `final14` was cut off when the previous Claude window ended: 345 tests had passed, no failures were logged, and it
    has no result line. It is superseded by `final15`.
  - Antigravity worked 11:12-14:50 (GRF-SCALE and Stage 21 are recorded above). It also changed 11 files under
    `backup_phase1_20261129_1148` **without a ledger entry**. Verified by diff against that backup:
    - `unified_orchestrator.py`: reads `total_gaps` (falls back to `gaps_detected`) and `native_sample_rate` (falls
      back to `sample_rate`); adds the limitation "No OCR model is run"; **changes `classify_audio` from False to True**
      for CCTV examinations (slower, PANNs on the CPU; noted for review).
    - `reports.py` and `report_generator.py`: the case ID is passed as the case and the report ID as a separate
      `report_ref` (it was passed as the case ID).
    - `media_authenticity.py`: legacy Integrity Score and CLEAN/VERIFIED presentation replaced by forensic-store
      assessments.
    - `forensic_viewer.py`: thumbnail prefers the `_raw` frame (KI-04).
    - Gatekeeper checks added before image detection (`image_evidence.py`, `OBJECT_DETECTION`) and enhancement
      (`enhancement_studio.py`, `ENHANCEMENT`). Operation names are free-form in `authorize_operation`, and both pass
      the source's own case.
    - `dashboard.py`: `cam_id` and `loc` are HTML-escaped, and the timebase badge reflects real anchoring instead of
      the fixed "TIMEBASE ANCHORED".
    - `theme.status_badge`: escaped.
    - `reid.py`: device chosen through `gpu_coordinator.choose_device`.
    - These are covered by the `final15` full run below; no separate targeted tests were run.
- **Reusable skills (P0)**: 8 new skills plus the security skill mirrored, in both `.claude/skills/` and
  `.agents/skills/` (identical copies; 21 skills in each tree).
  - New: `project-context` (state recovery), `safe-code-modification`, `python-debugging`, `audio-forensics`,
    `ai-model-benchmarking`, `model-selection-optimization`, `token-efficient-execution`, `ocr-document-intelligence`.
  - Mirrored into `.claude`: `trace-ai-web-ui-and-security`, with one stale line corrected (a GPU lock exists:
    `gpu_coordinator`) and a note that XSRF is not authentication.
  - The other requested topics map to existing skills and were not duplicated: project architecture
    (`trace-ai-system-architect`), database (`database-evidence-management`), forensics
    (`digital-forensics-evidence-integrity`), computer vision (`cctv-video-intelligence`,
    `object-tracking-cross-camera`), graph (`evidence-graph-engineering`), 3D (`blender-3d-forensic-reconstruction`),
    PROTECT (`protect-threat-assessment`), testing (`reliability-testing-engineering`).
  - Security has no skill named `security-review`, which would collide with Claude Code's built-in skill.
  - Verified: frontmatter (name equals folder, description of 1024 characters or fewer) checked by script for all 21
    skills in both trees. Claude Code discovery confirmed: this session listed all 9 skills after creation.
    Antigravity discovery not verifiable from Claude Code (files are in its documented
    `.agents/skills/<name>/SKILL.md` layout).
  - Pre-existing difference kept: 5 reference files exist only under `.agents/skills`.
- 14:57: **`final15` full regression** started on a fresh data clone. It includes PRO-RTSP, GRF-SCALE and the
  Antigravity P1 edits, but not the PROTECT rule pipeline below.
- **PRO-RULES, the stream pass applies the configured rules (PROTECT)**: implemented, integrated, target-tested.
  - Verified defect: `process_protect_stream_sample` imported 12 threat-engine functions but called only
    `check_after_hours`, `compute_incident_risk_score` and `correlate_security_incidents`. Consequences:
    - one track in a zone raised an alert on every sampled frame, up to the cap of 3;
    - a rule's `dwell_sec` (the simulation default rule says 1.0) was ignored;
    - the risk score was fed `dwell_sec=2.0` and `breach_count=1` as constants, a dwell that was never measured;
    - SCHEDULE_ENTRY was scored as "in restricted zone".
  - Now (`services/protect/protect_engine.py`):
    - Zone and schedule rules track zone entry per (rule, track) over the pass. The measured dwell must reach the
      rule's `dwell_sec` (default 0: fire on the first sampled frame). An untracked box cannot satisfy a dwell.
      Re-entries count as breaches. One alert per track per rule per pass.
    - The risk score gets the measured dwell, the breach count and `in_zone` only for zone rules. `dwell_basis` is
      recorded in the risk factors.
    - Frame-level rules run only when configured for the camera, at most once per pass, and also on frames with no
      detections:
      - CROWD_SURGE (count against threshold);
      - CAMERA_TAMPERING (image check, "not a confirmed act");
      - CONFRONTATION ("proximity rule, not a recognised action");
      - WEAPON_LIKE / WEAPON_OBSERVATION (COCO class name, "no weapon model is installed; not a weapon detection",
        with the detector's class confidence);
      - ABANDONED_OBJECT (stationary time against `threshold_sec`, no person within 100 px).
    - Rule-based alerts carry no model confidence. The column keeps the existing 0.0 convention used for acoustic
      alerts, and the risk factors say `NO_MODEL_CONFIDENCE`.
    - The cap of 3 alerts per pass is kept, and suppressed alerts are now reported (`alerts_suppressed`).
    - Simulation labels and the local-only notification channels are unchanged (C2).
  - Files: `services/protect/protect_engine.py`, new `tests/test_pro_rules_pipeline.py` (8 tests: one alert per track,
    dwell enforced and measured, untracked cannot satisfy a dwell, re-entry counted, five frame-level rules with honest
    labels, unconfigured rules never fire, cap reported, simulation labels). Backup
    `backup_pro_rules_20261129_145927`.
  - Targeted tests:
    - 8 OK;
    - all PROTECT suites plus `test_closure_acceptance` and `test_master_upgrade`: 56 OK.
  - Not done:
    - no precision or recall exists for any rule (no labelled data);
    - weapon model still absent;
    - no 24/7 daemon (bounded passes only);
    - physical RTSP NOT EXECUTED;
    - the PROTECT page has no editor for the new rule types yet: they can be created with `save_protect_rule`.
- **PRO-RULES, part 2: the rule editor and malformed rules**: implemented, integrated, target-tested.
  - The PROTECT rule editor offered `LINE_CROSS` (implemented nowhere) and `ACOUSTIC_IMPULSE` (acoustic alerts come
    from measured impulses in the simulation sweep, not from rules), so both saved rules that did nothing.
  - It now offers exactly the seven types the pass applies (`protect_engine.RULE_TYPE_HELP`, with each type's
    parameters and limitation shown).
  - Parameters JSON is validated before saving. Invalid JSON or a non-object is refused with an explanation.
  - In the pass, a malformed stored rule is skipped with one warning instead of stopping the pass. Existing
    `LINE_CROSS` rules stay listed, unchanged.
  - Files: `ui/pages/protect_workspace.py`, `services/protect/protect_engine.py`, `tests/test_pro_rules_pipeline.py`
    (+2 tests, 10 in total). Backup `backup_pro_rule_editor_20261129_150419`.
  - Tests: 30 OK (rules, RTSP, phase3c1, p2_1 simulation, m12 acoustic).
- **`final15` full regression (fresh data clone): 494 tests, 485 OK, 4 failed, 1 error, 4 skipped** (14:56-15:09,
  745.7 s).
  - All 5 were caused by one regression in Antigravity's unrecorded dashboard edit: `Timebase.all_anchored()` does not
    exist, so the dashboard raised `AttributeError` for every case with CCTV. The failures were
    `test_m15d_all_pages_real_data` and three `test_phase3c22_isolation` dashboard tests (one with two subtests).
  - Fixed in `ui/pages/dashboard.py`: `all(tb.is_anchored(s["source_id"]) for s in cctv)`. Backup
    `backup_dash_timebase_20261129_151314`.
  - `test_phase3c22_isolation` and `test_trace_ai_2_0`: 55 run, 54 OK. The one exception, test_07, needs the
    real-data clone; it passed in `final15`.
- **Gatekeeper on the remaining ingestion paths (FORENSICS)**: implemented, target-tested.
  - Speech transcription (`whisper_transcriber.transcribe_and_translate_audio`, operation `SPEECH_TRANSCRIPTION`):
    registered evidence must pass the Gatekeeper before the model loads. An unregistered path (voice dictation, test
    audio) is not evidence and is not gated, as for video detection. For CCTV the registered video is what is checked.
  - Document examination (`document_forensics.process_document_artifact`, `DOCUMENT_EXAMINATION`, with the case):
    checked after the ownership check.
  - Both pages and the batch job already show a refusal as an error.
  - Not gated: `detect_sound_events`, which takes raw samples, not a file; its callers handle files.
  - Files: `services/audio/whisper_transcriber.py`, `services/forensics/document_forensics.py`, new
    `tests/test_gk_ingestion_paths.py` (3 tests). Backup `backup_gk_paths_20261129_150728`.
  - Tests: 30 OK (gate, speech provenance, m5 documents, audio batch). Then 91 run, 86 OK; the 5 not passing were the
    dashboard regression above plus the data-dependent test_07.
- 15:14: `final16` full regression started (fresh data clone, all changes so far).
- **FND-QRY, FIND query normalisation (FIND)**: implemented, integrated (FIND page), target-tested.
  - Verified defects:
    - "bagpack", "back pack", "rucksack", "cellphone", "labtop", "umbrela", "bottel" and plurals were refused as
      unsupported (0 frames analysed), although each names a COCO class.
    - "car keys" searched for **cars**, "laptop bag" for laptops: any class word in the query counted.
    - "teddy bear" and "hot dog" also searched for bear and dog.
  - `services/find/finder_engine.py`:
    - `QUERY_VARIANTS`: spelling, spacing and same-object names, applied automatically with the note "Query normalised
      ...". Substitutes stay proxy-only or unsupported (wallet, keys, spectacles).
    - Head-noun rule: an object word directly followed by another object word ("car keys") is a modifier and is not
      searched; the note says so.
    - A shorter class inside a longer match is dropped.
    - Plural and compact-spacing fallbacks.
    - `suggest_query_class`: a close spelling (difflib, cutoff 0.85, words of 5 letters or more, never a rejected
      modifier) is only *suggested* ("Did you mean 'umbrella'?"), never searched automatically.
  - `ui/pages/find_workspace.py`: on an unsupported result, a "Search for 'X' instead" button puts the suggestion in
    the query box (on_click callback). The query text is now HTML-escaped in the unsupported banner and in the session
    header (it was inserted raw).
  - Files: `services/find/finder_engine.py`, `ui/pages/find_workspace.py`, new `tests/test_fnd_query_normalisation.py`
    (7 tests). Backup `backup_find_query_20261129_151930`.
  - Tests: 36 OK (new tests, `test_phase3a_find_reliability` including the KI-21 regression queries, find import,
    track continuity, motion gate).
  - Limitation: recognition quality is unchanged. The detector is still YOLOv8n COCO (80 classes); open-vocabulary
    search needs YOLO-World or OpenCLIP (approval required, `TRACE_AI_MODEL_EVALUATION.md` section 7).
- **GRF path weighting (EVIDENCE GRAPH)**: implemented, integrated (graph page "Find evidence path"), target-tested.
  - Correction to the earlier note: `evidence_path` **is** used, by the graph page's path tool
    (`ui/pages/evidence_graph.py`).
  - It used confidence-weighted Dijkstra. Rule-based links carry no confidence (distance 20), so two unreviewed AI
    proposals at 0.9 (distance 2.1 in total) were chosen over one direct rule-based fact (graph rule 6).
  - It now returns the shortest chain of recorded relationships (BFS, memoised evidential graph). Each hop keeps its
    relation, origin and review status. The page states the basis ("a route through the records, not a conclusion").
  - Files: `services/evidence_graph/analysis.py`, `ui/pages/evidence_graph.py`, new `tests/test_grf_path_weighting.py`
    (2 tests). Backup `backup_grf_path_20261129_152220`.
  - Tests: 40 OK (all graph suites, spoken terms, metrics, workspaces, graph over time, navigation).
- `final16` was cut off when the session was interrupted (207 tests had passed, none failed).
- 19:23: `final17` full regression started (fresh data clone, every change of the day).
- **Measured Antigravity's `classify_audio=True` change (orchestrator CCTV examinations)**
  - Method: `examination.run_tests` on a scratch copy of one real upload (`e5fb2bcc1794_WhatsApp_Video_...mp4`,
    5.6 MB), with isolated database and output paths.
  - Results: 30.9 s with audio classification off and 34.4 s with it on (+3.5 s, +11 %). All 10 tests COMPLETED either
    way. The original's SHA-256 was unchanged.
  - Decision: keep the change; the cost is moderate at this size. Longer recordings scale with audio length; not
    measured. Script: `scratchpad/m0/bench_classify_audio.py`.
- **R3D-DEF KI-05: calibration resolution check (HYBRID 3D)**: implemented, integrated (Evidence 3D page),
  target-tested. No schema change.
  - Defect: a ground-plane homography (pixels of the image it was measured on) was applied to any recording with the
    same camera ID, whatever its resolution. Every floor position was wrong without a warning.
  - `services/reconstruction/scene_spec.py`:
    - `usable_calibrations` now also refuses a calibration whose stored `image_width` x `image_height` differs from a
      recording of that camera (when both are known).
    - New `calibration_exclusions(sources)` gives the reason.
    - The scene treats such a camera as uncalibrated (schematic).
    - The case check is unchanged: another investigation's calibration is still not shown at all.
  - Page: the status table says "not applied: calibrated on a 1280x720 image, but X is 640x360; recalibrate on this
    recording". The calibration panel explains it and allows saving a new one (before, the panel would have called it
    "another investigation's calibration" and disabled saving).
  - Files: `services/reconstruction/scene_spec.py`, `ui/views/reconstruction_3d_view.py`, new
    `tests/test_r3d_calibration_resolution.py` (3 tests). Backup `backup_r3d_calres_20261129_192618`.
  - Tests: 76 OK (new tests, `test_reconstruction_3d` with real Blender, `test_phase3c22_isolation`, durable
    reference, compare, classification provenance).
  - Still open in KI-05: calibrations are still stored one per camera ID (a second resolution needs its own
    calibration, which replaces the first). Per-source storage needs a schema change (owner decision).
- **`final17` full regression (fresh data clone): 516 tests, 512 OK, 0 failed, 0 errors, 4 skipped** (19:25-19:42,
  1008 s).
  - It covers every change up to GRF path weighting. It does not include KI-05 calibration, the hub case selection or
    the navigation regrouping: final17's clone has the old `scene_spec.py` and `reconstruction_3d_view.py` (checked by
    SHA-256).
  - Owner decision 19:45: development first; no further full regression until the dedicated validation phase.
    `final18` was not run.
- **Skills check (owner item 3)**: all 9 skills are present with identical SHA-256 in `.claude/skills` and
  `.agents/skills`, with valid frontmatter. Claude Code discovery verified. **Antigravity discovery of the 8 new
  skills: UNVERIFIED.** Antigravity's own Stage 21 entry shows it reads `.agents/skills`, but that ran before these
  skills existed.
- **Calibration storage design, assessed only (owner item 4; no migration made)**
  - Today: `camera_calibration` has one row per `camera_id` and a pixel homography for one image size. Since KI-05
    part 1 it is refused for other resolutions.
  - Additive design: a new table `camera_calibration_by_source` (source_id, camera_id, image_width, image_height,
    homography and points, rms, method, notes, created_at, superseded_at), keyed by source_id with versions.
    - Created with `CREATE TABLE IF NOT EXISTS` (schema 19 to 20). Nothing is altered or dropped.
    - Existing rows are copied in by a one-time, idempotent backfill. The legacy table stays and is still written (dual
      write), so older code reads what it did before.
    - Lookup order: the exact source; then the same camera at the same resolution in the same case; then the legacy
      row if the resolution matches.
  - Migration implications: schema version bump; a database backup is required first (database skill); the backfill
    is read-only on the legacy table.
  - Rollback: restore the previous code; the new table is simply unused (no drop needed). Or restore the pre-migration
    database backup.
  - Risks: the two stores can diverge if the legacy row is edited outside the app; delete must handle both stores.
  - Needs owner approval (schema change).
- **Application organisation assessment (owner item 5)**
  | Requirement | Status |
  |---|---|
  | CASE SELECTION as step 1 | IMPLEMENTED 19:36: the Platform Hub selector (below); INVESTIGATE pages are case-scoped (fail-closed) |
  | FIND workspace | IMPLEMENTED as one page (HOME/SHOP environments, query, reference photo, footage forensic status, tracking, results, review, send to INVESTIGATE); not organised into named modules (INCOMPLETE) |
  | INVESTIGATE: three divisions in navigation | IMPLEMENTED 19:39 (below): Visual (CCTV analysis, image evidence, 3D), Audio (audio analysis), Network & Graph (evidence graph, event timeline) |
  | Six forensic workstations | IMPLEMENTED: integrity check, acoustic forensics, coverage, hypothesis lab, enhancement studio, document forensics (own sidebar group). `media_authenticity.py` is not reachable from navigation (orphan page) |
  | PROTECT: three divisions | INCOMPLETE: one page with tabs (feeds and simulation, alerts, rules, notifications, incident graph, correlations); audio exists only as simulation impulses; no division structure |
  | Unified evidence upload / central library / routing | PARTIAL: one Evidence upload page with a case library for INVESTIGATE; FIND keeps its own footage store; PROTECT imports alerts into a case |
  | Shared services (Gatekeeper, forensic core, GPU coordinator, case scope, custody) | IMPLEMENTED and shared |
  | Future architecture (GeoVision, TIFE, VoiceGuard, city-scale, enterprise) | NOT STARTED (roadmap only; coverage analysis is the nearest existing piece) |
- **X-ORG step 1, case selection on the Platform Hub**: implemented, integrated, target-tested.
  - New `ui/components.case_selector()`. The session's `active_investigation_id` is the single source of truth, as on
    Evidence upload. The hub shows "1 · Select the investigation case" before "2 · Select workspace", with the active
    case, what each workspace does with it, and a link to open a new case.
  - Files: `ui/components.py`, `ui/pages/landing.py`, new `tests/test_x_org_hub_case_selection.py` (2 tests).
    Backup `backup_hub_case_20261129_193621`.
- **X-ORG INVESTIGATE divisions in navigation**: implemented, target-tested.
  - The sidebar groups are now Case; Digital Forensics 2.0 (the six workstations, unchanged); Visual Intelligence;
    Audio Intelligence; Network & Graph Intelligence; Review & Report.
  - Page files and URLs are unchanged, so bookmarks and `switch_page` paths still work. No test depends on group names.
  - File: `app.py`. Backup `backup_nav_divisions_20261129_193858`.
  - Tests: 53 OK (hub, navigation, isolation suites).
- **X-ORG PROTECT divisions**: implemented; quick page check only (owner: development first).
  - PROTECT tabs are built by name and grouped as Visual (Feeds & Simulation; Rules & Zones), Audio (new: Acoustic
    Events), Graph (Incident Network; Correlated Incidents), and Operations (Alert Centre; Notifications &
    Escalation). They are mapped back to their historical positions, so each tab's code is unchanged.
  - The new Audio tab lists acoustic-impulse alerts with honest limits: no live RTSP or microphone audio, no speech or
    diarization in PROTECT, no trained sound model in PROTECT.
  - File: `ui/pages/protect_workspace.py`. Backup `backup_protect_divisions_20261129_194424`. Check: 2 PROTECT page
    tests OK.
- **X-ORG FIND modules**: implemented; no tests run.
  - A module map caption, and the sections named Module 1 (CCTV examination and footage forensics), 2 (reference-image
    search), 3 (object discovery), 4 (sightings and evidence review), 5 (tracking), 6 (object graph) and 7 (send to an
    investigation).
  - Files: `ui/pages/find_workspace.py`, `tests/test_fnd_occ_track_continuity.py` (heading text updated). Backup
    `backup_find_modules_20261129_194511`.
- Paused (not started; no edits): Repository "evidence library" view with origin (INVESTIGATE upload / FIND import /
  PROTECT import) from custody events. Interrupted by the owner's subagent installation request.
- **Claude Code subagents installed (owner request 19:50)**
  - Created 9 project agents in `.claude/agents/`: `trace-architect`, `visual-intelligence`, `audio-intelligence`,
    `digital-forensics`, `graph-intelligence`, `protect-intelligence`, `reconstruction-3d`, `security-reviewer`,
    `integration-reviewer`.
  - Team rules and invocation: `.claude/TRACE_AI_AGENT_TEAM.md`.
  - Format: Markdown with YAML frontmatter (`name`, `description`, `tools`, `model: inherit`). Fields this version may
    not support were not used; each agent reads its skills by path.
  - Tools: the two reviewers are read-only (Read, Grep, Glob). The 7 development agents have Read, Grep, Glob, Bash,
    Edit and Write, with written scope limits and collaboration rules.
  - Verified by script: frontmatter valid, name equals file name, no duplicates, no clash with built-in agent types,
    tools recognised, all referenced code, skill and document paths exist.
  - Before: no `.claude/agents/` folder, no `CLAUDE.md`, no project `settings.json`, no user-level agents. Skills were
    left untouched (21 in each tree).
  - Loading: agents load at session start, so the session must be restarted (or the VS Code window reloaded) before
    they appear in `/agents` or can be delegated to. Not yet verified in a new session.
  - No application source code changed for this task.
- **X-EVID central Evidence Library view (resumed task; INVESTIGATE / cross-workspace)**: implemented, integrated
  (Repository > Original files), smoke-tested.
  - New `services/evidence_library.py` (read-only):
    - `case_library(case_id)` lists every registered file of the case once.
    - Each row has its route: INVESTIGATE upload, FIND import (custody event `IMPORTED_FROM_FIND`) or PROTECT import
      (`IMPORTED_FROM_PROTECT`, or the legacy `src_prot_` prefix).
    - It also has the reference back to the origin (FIND search `SRCH-...`, PROTECT alert `ALT-...` or incident
      `INC-...`, parsed from custody details), routed or registered time, Gatekeeper lifecycle state, custody event
      count, file present and SHA-256.
    - An empty case ID returns nothing (never all cases).
  - Repository page: an "Evidence library" block with counts per route, a route filter and the table, above the
    per-file identity view.
  - Files: `services/evidence_library.py`, `ui/pages/repository.py`, new `tests/test_x_evid_library.py` (2 tests).
    Backup `backup_evidence_library_20261129_194933`. Smoke check: 5 OK (with `test_x_flow_navigation`).
  - Not done: FIND footage that was never imported still lives only in FIND's store (by design: FIND works without a
    case); a single upload page for all three workspaces does not exist.
  - Delegation note: the 9 new subagents are not loaded in this session (they load at session start), so this was
    implemented directly.
- **PRO-RULES part 3: rule editor form fields (PROTECT)**: implemented, integrated, smoke-tested.
  - Labelled fields replace JSON-only entry: zone points as `x,y; x,y` (at least 3), object classes, dwell, schedule
    hours, crowd threshold, unattended seconds. Only the keys the chosen type uses are saved
    (`protect_engine.build_rule_params`, `parse_zone`, with validation). Raw JSON remains as an optional override.
  - Files: `services/protect/protect_engine.py`, `ui/pages/protect_workspace.py`, `tests/test_pro_rules_pipeline.py`
    (+1 test). Backup `backup_pro_rule_form_20261129_195204`. Check: 11 OK.
- **Blocked: OCR (RapidOCR) install refused by the auto-mode permission check.** The dry run showed it would add only
  pyclipper 1.4.0, rapidocr-onnxruntime 1.4.4, shapely 2.2.0 and six 1.17.0, and change no existing package. No
  workaround was attempted. It needs the owner to run the install or add a permission rule. No OCR, PDF-text, CLIP,
  FAISS, transformers, SpeechBrain, pyannote, spaCy or GLiNER package is installed.
- Agents: a read-only integration review was delegated to a background agent briefed with
  `.claude/agents/integration-reviewer.md` (the project agents themselves load only in a new session).
- **KI-14 remainder: 3D reconstructions in the evidence graph (GRAPH / 3D)**: implemented, integrated (graph build),
  smoke-tested.
  - New node type `3D Reconstruction (derived)` (`r3d:<R3D-ref>`), part of `STRUCTURAL_TYPES`.
  - New relation `VISUALISED_IN` (recording to reconstruction): registry origin, no confidence, not evidential, and in
    `analysis.STRUCTURAL_RELATIONS`, so paths, communities and centrality ignore it.
  - Loaded by `load_case_data` from `reconstruction_registry` only for the case, and only references whose recordings
    all belong to it (in single-source mode, those using the source). Added to `CaseData.fingerprint()`, so a new
    version rebuilds the cached graph. A missing recording becomes a counted broken reference.
  - The node carries the reference, latest version, content ID and "a visualisation; not evidence". It has no
    epistemic class of its own: its contents keep their labels inside the scene.
  - Styled in the Cytoscape view and schema. The graph contract (skill reference) said reconstructions are not graph
    inputs; that is now outdated for this one input (the skill text is not updated).
  - Files: `services/evidence_graph/{schema,analysis,engine}.py`, `ui/components_graph/cytoscape_viewer.py`, new
    `tests/test_grf_reconstruction_node.py` (2 tests). Backup `backup_grf_r3d_20261129_195359`.
  - Check: 24 OK (with `test_evidence_graph`, `test_m9_graph_metrics`).
- **Integration review by a delegated read-only agent (19:51-19:56), and fixes**
  - Review result: all 8 of today's features are reachable from navigation and call the real backend. It found 8
    gaps; all fixed:
    1. FIND never showed how a query was read. The page now shows the note: "Query normalised ...", "only describes
       the object", "Did you mean".
    2. Path hops preferred the highest confidence, so an AI proposal won over a parallel rule fact. A non-AI origin
       now wins first. The path table gains a "Review" column.
    3. CCTV background jobs were invisible in Settings, and a foreground run could analyse a recording already in a
       background job. `cctv_jobs.active_sources()` lets the foreground run skip those recordings with a warning, and
       Settings lists the case's CCTV jobs.
    4. The Settings "not cancelled" warning was wiped by an immediate rerun. It now reruns only on success.
    5. The Evidence Library labelled a file first uploaded and later re-imported as an import. The route is now how
       the file first entered the case, with "later FIND/PROTECT import: ref". Test records are excluded, as on the
       rest of the page.
    6. PROTECT said a malformed rule "would stop every pass"; the engine skips it. The wording now matches, and the
       JSON wording appears only for JSON input.
    7. The Hub advertised SHOP as available. It now says "HOME environment (SHOP coming soon)".
    8. The foreground CCTV save now passes `investigation_id`. The FIND import actor stays the generic self-declared
       label: the FIND page has no reviewer-name field.
  - Not changed: `media_authenticity.py` is still unreachable. The review found it duplicates Forensic integrity
    (`run_authenticity_audit` already runs in the orchestrator), so it is kept, not linked and not deleted.
  - Files: `ui/pages/{find_workspace,evidence_graph,settings,protect_workspace,landing,cctv_analysis}.py`,
    `services/evidence_graph/analysis.py`, `services/evidence_library.py`, `services/detection/cctv_jobs.py`.
    Backups `backup_review_fixes_20261129_195709`, `backup_cctv_jobs_gap_20261129_195728`.
  - Quick check: 29 OK.
- Also added (not yet in the UI): `services/audio/channel_analysis.py` (AUD-CH). It decodes each channel separately
  (no downmix, read-only) and measures level, peak, clipping and activity per channel, and correlation, level
  difference and simultaneous activity per pair. It names dual mono, phase inversion, a silent channel, and separate
  activity "consistent with one source per channel (e.g. a dual-channel call)", never identity. Verified on 4
  synthetic layouts.
- **AUD-CH, stereo / multichannel analysis (AUDIO INTELLIGENCE)**: implemented, integrated (Audio page "Channels"
  panel, on demand), smoke-tested.
  - `services/audio/channel_analysis.py` (see the note above). The page runs it through the Gatekeeper
    (`CHANNEL_ANALYSIS`, with the case), writes an audit entry, and shows per-channel and per-pair tables with the
    layout note.
  - Files: `ui/pages/audio_analysis.py`, new `tests/test_aud_ch_channel_analysis.py` (3 tests: layouts, original
    unchanged, page panel). Backup `backup_aud_channels_20261129_195956`. Check: 3 OK.
  - The `audio-forensics` skill was updated in both trees.
  - Not done: per-channel transcription (still mono) and diarization (no model installed).
- **AUD-CH part 2: per-channel transcription (AUDIO INTELLIGENCE, call forensics)**: implemented, integrated (Audio
  page "Transcribe each channel separately", shown for 2 or more channels), smoke-tested.
  - `channel_analysis.extract_channel_wav`: one channel as a 16 kHz mono WAV derivative in
    `audio_evidence/channels/`, named by source, channel and original SHA-256 prefix, with a `.provenance.json`
    (original and derivative SHA-256, channel, method). The original is only read.
  - `whisper_transcriber.transcribe_and_translate_audio(channel=n)`: segment IDs and the word-timing file are keyed
    `<source>_ch<n>`, so channels never overwrite each other or the mono transcript. Observation text starts
    "[Channel n]". Without `channel` the behaviour is byte-for-byte as before. Segments are labelled by channel,
    never by person.
  - The page saves the segments to the case and writes an audit entry per channel naming the derivative and its hash.
  - Files: `services/audio/{channel_analysis,whisper_transcriber}.py`, `ui/pages/audio_analysis.py`, new
    `tests/test_aud_ch_channel_transcription.py` (2 tests, stubbed Whisper). Backup
    `backup_aud_ch_transcribe_20261129_200137`. Check: 11 OK (with channel analysis and m7 speech provenance).
  - Limitation: the graph's spoken-term mentions read only the mono word-timing file (`read_word_timings(source)`),
    so per-channel vocabulary is not yet used for mentions.
- AUD-CH part 3: `whisper_transcriber.read_vocabulary(source)` combines the vocabulary of the mono and per-channel
  transcriptions. The graph's spoken-term builder uses it, closing the limitation above. Backup
  `backup_vocab_channels_20261129_200326`.
- **Unified intake design, by a delegated read-only architect agent (20:00-20:03)**
  - Inventory: 9 upload or registration paths.
    - Only the INVESTIGATE upload (`intake.register_upload`, also used by Forensic integrity) both hashes and
      registers the Gatekeeper lifecycle.
    - The FIND import, the PROTECT import and the Settings sample loader write no lifecycle (it is backfilled later on
      the first Gatekeeper check).
    - No intake path writes an intake custody event with route or origin.
    - Validation is split (video-only metadata checks versus `validate_evidence_file`); photos and audio are not
      validated at INVESTIGATE intake.
    - Duplicate detection differs per route.
  - Defects found:
    1. `SIM-VID-` IDs have one-second resolution with `INSERT OR REPLACE`, so two simulation uploads in the same
       second overwrite each other's row.
    2. The Settings sample loader reuses any same-named file in uploads/, so it can register the wrong file.
    3. FIND re-saves the reference image on every rerun.
    4. **The FIND page lists every case's evidence when no FIND footage exists** (find_workspace.py:284, :340-354).
    5. The PROTECT import does not re-check a clip's hash on re-import.
  - Design (no schema change): one `intake.ingest_evidence(payload, modality, route, case_id=None, origin_ref, ...)`.
    It stores or references the file, hashes it (with an expected-hash check), validates every modality, checks for
    duplicates by full SHA-256, registers the source and lifecycle when bound to a case, writes an
    INTAKE / IMPORTED_FROM_* custody event (`route=`, `origin=`), and queues the examination with the expected hash.
    The shared reference across workspaces is the full SHA-256. Lifecycle for footage outside any case would need an
    additive table (owner approval).
  - Ten-step order, each step testable. Implementation follows.
- **CASE ISOLATION FIX, FIND fallback (defect 4 above)**: implemented, smoke-tested.
  - With no FIND footage in an environment, the FIND page offered every registered source of every investigation,
    of all modalities. It now offers only the **active case's CCTV recordings**, and none when no case is selected
    (the message points to the Hub).
  - Files: `ui/pages/find_workspace.py`, new `tests/test_find_case_scope.py` (2 tests; the first fails on the old
    code). Backup `backup_find_scope_20261129_200435`. Check: 2 OK.
- **PROTECT simulation upload ID collision (defect 1)**: fixed. `save_protect_sim_footage` IDs gain a random suffix,
  and the insert is a plain INSERT, no longer INSERT OR REPLACE. A collision now fails loudly instead of overwriting a
  row. Existing rows are untouched. File: `storage/db_manager.py`. Backup `backup_sim_id_20261129_200615`. Not
  separately tested.
- **Unified intake, steps 2-4 (no schema change)**: implemented, smoke-tested.
  - `intake.record_intake` writes an `INTAKE` custody event with `route=`, `origin=` and `case=` (or `UNASSIGNED`).
  - `intake.ensure_lifecycle` registers the Gatekeeper lifecycle only when none exists (never resets QUARANTINED).
  - `register_upload` now writes the INTAKE event (route INVESTIGATE upload).
  - The FIND import and the PROTECT import (snapshot and clip) now register the lifecycle at import, after their
    IMPORTED_FROM_* event, so the Evidence Library route stays correct.
  - Files: `services/media/intake.py`, `services/find/find_import.py`, `services/protect/protect_engine.py`, new
    `tests/test_x_intake_custody.py` (3 tests). Backup `backup_intake_steps_20261129_200650`.
  - Check: 36 OK (find import, PROTECT import custody, m5, p2_2 upload compatibility, library, custody seal), then
    3 OK.
  - Remaining design steps:
    - 5: the Settings sample loader (same-name file reuse);
    - 6: the FIND upload and reference image (reference re-saved on every rerun);
    - 7: the PROTECT simulation upload;
    - 8: voice narration;
    - 9: the library reads `route=`;
    - 10: lifecycle for footage outside any case (additive table, needs approval);
    - full `ingest_evidence` consolidation.
- **Unified intake, steps 5-6**: implemented, smoke-tested.
  - Settings sample loader:
    - It compares SHA-256 before reusing a same-named file in uploads/. A different file gets a `<sha12>_<name>`
      copy instead of being registered in the sample's place (defect 2).
    - It registers the lifecycle (only if none exists) and writes an INTAKE custody event (route Settings sample
      loader).
  - FIND reference image: saved once per upload (Streamlit `file_id`), no longer re-saved on every rerun (defect 3).
  - Files: `ui/pages/settings.py`, `ui/pages/find_workspace.py`. Backup `backup_intake_step56_20261129_200913`.
  - Check: 25 OK (Settings-related suites and FIND case scope). No dedicated test for the same-name case yet.
- **Unified intake, steps 7 and 9**: implemented, smoke-tested.
  - FIND footage uploads and PROTECT simulation uploads now write an INTAKE custody event with `case=UNASSIGNED`
    (they belong to no case until imported) and their route (`FIND HOME upload`, `PROTECT simulation upload`).
    Failure to write it is logged and never blocks the upload.
  - The Evidence Library takes the exact route from the INTAKE event (`route=`, for example "Settings sample loader");
    older files fall back to "INVESTIGATE upload".
  - Files: `services/find/finder_engine.py`, `services/protect/protect_engine.py`, `services/evidence_library.py`.
    Backup `backup_intake_step7_20261129_201230`.
  - Check: 28 OK (m1_m2 FIND uploads, p2_1 simulation, library, intake custody, p2_2 upload compatibility).
  - Remaining: step 8 (voice narration: pass the case and record intake); the consolidation into one
    `ingest_evidence`; step 10 (lifecycle for footage outside any case: additive table, approval).
- **Unified intake, step 8: voice narration**: implemented, smoke-tested.
  - `save_and_transcribe_voice_narrative(case_id=)` now writes an INTAKE custody event (route "Voice narration (3D
    reconstruction)", with the stored file's SHA-256), and the hybrid 3D view passes the active case.
  - Files: `services/reconstruction/voice_input.py`, `ui/views/hybrid_3d_view.py`. Backup
    `backup_intake_step8_20261129_201350`. Check: `test_forensics_2_0_and_3d` (see the run).
  - Steps 2-9 of the intake design are now done as wrappers around the existing writers; a single `ingest_evidence`
    consolidation remains.

## SESSION 2026-11-29 evening (Claude Code; the 9 project agents are now loaded)
- **Coordination**: unified-intake consolidation is delegated to the `trace-architect` agent (background). It owns
  `services/media/intake.py`, `save_uploaded_find_video` / `save_uploaded_reference_image` in `finder_engine.py`,
  `save_uploaded_sim_video` in `protect_engine.py`, the Settings sample-loader block and
  `tests/test_x_ingest_evidence.py`. The coordinator edits other files only.
- **X-ORG Platform Hub, level 1**: implemented, smoke-tested.
  - New `ui/components.case_panel()`:
    - open an existing case (shared selector);
    - **Create a new case** (title required, case number, lead investigator stored as "(self-declared)",
      description; the new case becomes active; audit entry);
    - case card: title, ID, number, status, lead, opened, and counts (evidence files by type and route,
      observations, examinations done and open, custody records).
  - Files: `ui/components.py`, `ui/pages/landing.py`, `tests/test_x_org_hub_case_selection.py` (+2 tests). Backup
    `backup_hub_panel_20261129_201826`. Check: 6 OK.
- **X-ORG INVESTIGATE, eight sections**: implemented (sidebar).
  - The groups are:
    1. Case & Evidence;
    2. Digital Forensics 2.0 (six workstations);
    3. Visual Intelligence;
    4. Audio Intelligence;
    5. Network & Graph Intelligence;
    6. Multimodal Correlation (fusion layer: event timeline, multi-camera and graph workstation);
    7. Hybrid 3D Reconstruction;
    8. Review, Findings & Reports.
  - Page files and URLs are unchanged. File: `app.py`. Backup `backup_nav_eight_20261129_201940`.
- **X-ORG PROTECT LIVE / RECORDED**: the mode options are now "RECORDED — Testing & simulation on recorded footage"
  and "LIVE — RTSP / IP camera monitoring". The help text says physical cameras are not validated. The branch token
  "Testing" is kept. Files: `ui/pages/protect_workspace.py`, `tests/test_pro_rtsp_robustness.py`. Backup
  `backup_protect_modes_20261129_202014`.
- Check after these changes: 22 OK (PROTECT page and rules, navigation, reconstruction node, phase3c1).
- **VIS-TRK, tracker choice (VISUAL INTELLIGENCE)**: implemented, integrated (CCTV analysis page, foreground and
  background), smoke-tested.
  - `yolo_detector.TRACKERS`: ByteTrack (default, unchanged), BoT-SORT (camera-motion compensation, ReID off, no
    extra model) and OC-SORT (aimed at occlusion). All are bundled with the installed Ultralytics 8.4; nothing was
    downloaded.
  - An unknown name is refused before processing. The choice is recorded in the background job record and in both
    audit lines.
  - Files: `services/detection/{yolo_detector,cctv_jobs}.py`, `ui/pages/cctv_analysis.py`, new
    `tests/test_vis_tracker_choice.py`. Backup `backup_tracker_choice_20261129_202239`.
  - Check: 7 OK. All three trackers ran with real YOLO on a synthetic clip.
  - Not done: no comparison of the trackers' accuracy (no labelled tracking data; IDF1 and HOTA need MOT-style ground
    truth), so the default stays ByteTrack. Status: IMPLEMENTED, NOT YET VALIDATED.
- **Model and dataset selection update**: `TRACE_AI_MODEL_EVALUATION.md` section 8 (backup
  `backup_model_eval_20261129_202426`) covers:
  - what is usable without any install (bundled trackers, YOLOv8n, faster-whisper tiny, Silero, PANNs, PyAV);
  - new visual candidates (YOLO11, RF-DETR, SigLIP, SAM2), audio candidates (ECAPA, WeSpeaker, AASIST, DeepFilterNet,
    Demucs), and OCR options;
  - a dataset plan with licence notes (MOT17/20, UCF-Crime, ShanghaiTech, LVIS/Objects365, VisDrone,
    AudioSet/FSD50K/ESC-50, AMI, LibriSpeech, ASVspoof).
  No accuracy figure is quoted and nothing was downloaded.
- **Recommendation on `ui/pages/media_authenticity.py`** (owner decision; no change made)
  - It is unreachable. After Antigravity's rewrite it lists forensic-store examinations, which the Forensic integrity
    workstation already shows. Its audit call duplicates `run_authenticity_audit`, which the unified orchestrator
    already runs.
  - **Recommended: retire it.** The minimal reversible form is to replace its body with a short notice and a
    `page_link` to Forensic integrity, keeping the file; deletion is optional and needs approval. Integrating it as a
    seventh forensic page would duplicate an existing workstation.
- **Evidence Library status columns**: each row now also shows the processing status, the latest *completed*
  forensic examination (assessment and exam ID, or "no completed examination"), the observation count and how many
  are pending review. Files: `services/evidence_library.py`, `ui/pages/repository.py`. Backup
  `backup_library_status_20261129_202455`. Check: 8 OK (library and Hub).
- **Unified intake, consolidation (by the `trace-architect` agent; verified by the coordinator)**: implemented,
  integrated, smoke-tested.
  - `intake.ingest_evidence` is now the one intake step.
    - Stores a copy or registers an existing file in place; SHA-256; optional expected-hash check (escalation only for
      registered sources).
    - Gatekeeper validation for every modality; duplicate check by full SHA-256.
    - Case-bound: source record, `ensure_lifecycle` and INTAKE custody event. Unassigned (FIND, PROTECT simulation):
      the caller's own table writer and an INTAKE event with `case=UNASSIGNED`.
    - Rejection: `INTAKE_REJECTED` custody event, and quarantine of a file this call wrote. An empty or unknown case
      is refused before anything is stored.
    - New dataclass `IngestResult`; read-only helper `sources_with_sha256`.
  - All five writers use it: `register_upload` (thin wrapper; signature, `IntakeResult` and messages unchanged), FIND
    footage, FIND reference image, PROTECT simulation upload, Settings sample loader.
  - Deliberate behaviour changes (from the agent's report):
    1. Photos and audio are now validated at INVESTIGATE intake: corrupt photos and audio under 16 bytes are
       rejected. CCTV that opens but has 0 frames is rejected.
    2. Every rejection writes `INTAKE_REJECTED`.
    3. An existing QUARANTINED state is never reset.
    4. A different file with the same 12-character ID is refused, never overwritten.
    5. FIND and PROTECT examinations are queued with the stored hash.
    6. The Settings loader skips registered samples before copying, verifies copies, and quarantines unreadable
       samples (archive originals untouched) instead of registering them with zero metadata.
    7. A corrupt FIND reference image is quarantined, and the page shows its own "invalid image" message.
  - No schema change, no `db_manager.py` edit, nothing deleted.
  - Files: `services/media/intake.py`, `services/find/finder_engine.py` (two functions),
    `services/protect/protect_engine.py` (`save_uploaded_sim_video`), `ui/pages/settings.py` (loader block), new
    `tests/test_x_ingest_evidence.py` (8 tests). Backup `backup_ingest_20261129_202114`.
  - Checks:
    - agent: 45 OK (targeted) plus 2 OK (phase3c22 intake methods);
    - coordinator's independent re-run of every suite using the intake paths (closure acceptance, find import,
      forensics 2.0 and 3D, m1_m2, m5, m6 quarantine, m6b, master upgrade, p2_2, phase3c22 isolation, tracker choice,
      ingest, intake custody, CCTV background): **128 OK**.
  - Remaining:
    - step 10 (Gatekeeper lifecycle for footage outside any case) needs an additive table: owner approval;
    - Gatekeeper validation re-hashes stored files (extra I/O on large videos);
    - no UI test of the Settings loader.
- **More graph inputs (by the `graph-intelligence` agent; verified by the coordinator)**: implemented, integrated
  (graph build, Cytoscape styles), smoke-tested.
  - Three case-scoped record types are graph inputs (all in `CaseData.fingerprint()`, failure-tolerant loaders, in
    `STRUCTURAL_TYPES`, relations in `STRUCTURAL_RELATIONS`; never in `EVIDENTIAL_RELATIONS`; origin Evidence
    registry; confidence None):
    - `fx:<exam_id>` "Forensic examination", the latest per recording, with `src -EXAMINED_BY-> fx`. It carries the
      stored assessment, status, hash status and the note "an indicator about the file, not proof".
    - `alert:<id>` "PROTECT alert (rule-based candidate)", with `alert -IMPORTED_AS-> src`. Only alerts whose
      `investigation_id` is the case; simulation is marked; "not a confirmed incident".
    - `findsearch:<SRCH>` "FIND search", with `src -IMPORTED_FROM_FIND-> findsearch`, from the case's custody events.
      It does not duplicate the `FIND-*` sightings.
  - Epistemic classes: examination and alert nodes INFERRED, FIND search ESTIMATED. The coordinator also set the 3D
    reconstruction node to ESTIMATED: the viewer had shown it as HYPOTHETICAL with an unknown-type warning (backup
    `backup_r3d_class_20261129_203714`).
  - Files: `services/evidence_graph/{schema,engine,analysis}.py`, `ui/components_graph/cytoscape_viewer.py`, both
    `graph-contract.md` copies, new `tests/test_grf_more_inputs.py` (5 tests). Backup
    `backup_grf_inputs_20261129_202439`.
  - Checks:
    - agent: 87 OK;
    - coordinator re-run of all graph suites, phase3c22 isolation, navigation and Hub: **104 OK**.
  - Limitations:
    - no inspector panel or navigation button for the new nodes;
    - alerts are on the PROTECT stream clock, so they are not placed on the timeline;
    - not measured with `bench_graph_scale.py`;
    - edge styling in `core/provenance` falls back to INFERRED for the new relations.
- **Graph record navigation (owner task 1)**: implemented, integrated, smoke-tested.
  - In the graph's item panel, record nodes show "a record ABOUT the evidence" plus their key facts, and a button:
    - Examination: "Open the examination record" opens Forensic integrity, which shows that examination
      (`render_exam_detail`, case ownership checked), with a Close button.
    - PROTECT alert: "Open the alert record in PROTECT" shows a card at the top of PROTECT: title, priority, status,
      the ORIGINAL times (monitoring pass clock and stream seconds, "not a verified event time"), rule, category,
      risk, case, incident, snapshot and clip paths, and the snapshot image if present.
    - FIND search: "Open the FIND search" opens that search session on the FIND page (environment and session
      state).
  - Case context is unchanged throughout.
  - Files: `ui/pages/{evidence_graph,forensic_integrity,protect_workspace}.py`, new
    `tests/test_grf_record_navigation.py` (3 tests, reusing the graph agent's fixtures). Backup
    `backup_graph_record_nav_20261129_204538`. Check: 8 OK.
- **OCR preparation (no install)**: implemented, integrated, smoke-tested.
  - New `services/forensics/ocr_engine.py`: an optional RapidOCR adapter. `available()` is False until the owner
    approves the install. Once installed, `recognise()` returns text plus a box and model confidence for every line,
    with method and version.
  - `document_forensics.process_document_artifact` uses OCR only when no investigator text is given and the engine is
    installed. The metadata records `text_origin` (investigator transcription / `ocr:<engine> <version>` /
    segmentation summary), `ocr_lines` and `ocr_status`.
  - The Document page shows the OCR status honestly ("not available ... waiting for the owner's approval").
  - Files: `services/forensics/{ocr_engine,document_forensics}.py`, `ui/pages/document_forensics.py`, new
    `tests/test_ocr_prep.py` (3 tests, stubbed engine). Backups `backup_ocr_prep_20261129_204726`,
    `backup_ocr_page_20261129_204737`. Check: 23 OK (with the Gatekeeper ingestion and m5 document suites).
  - After approval: install, then add real-image CER/WER checks on non-case documents.
- **Timeline sources (by the `trace-architect` agent; verified by the coordinator; owner task 2)**: implemented,
  integrated, smoke-tested.
  - New `services/events/timeline_sources.py` (read-only, case-scoped):
    - Acoustic events of the case's own recordings: "anchored" (absolute time) only when the recording has a
      verified start; otherwise "source-relative", grouped per recording. Stored times are unchanged; rule-based
      labels say "no model confidence".
    - PROTECT alerts imported into the case: `timestamp_str` and `timestamp_sec` kept exactly; basis "PROTECT pass
      wall clock, unverified"; never paired; simulation flagged.
    - Co-occurrence only through `Timebase.compare_intervals` (same recording, or both anchored), 2 s window,
      "co-occurrence, not causation".
  - New third tab "Alerts and acoustic events" on `ui/pages/event_timeline.py`; existing tabs and keys unchanged.
  - New `tests/test_timeline_sources.py` (8 tests). Backup `backup_timeline_20261129_204640`.
  - Checks: agent 8 + 7 OK; coordinator re-run 25 OK (timeline sources, p0 event scoping, graph inputs, phase3c22
    selection).
  - Limitations:
    - an alert cannot be anchored to a recording (would need a field: approval);
    - acoustic events are not yet paired with observations of the same recording;
    - the import-ID rule now exists in three places, with a test that they agree.
- **Fix of the agent's finding: no start time on imported PROTECT records**: implemented, smoke-tested.
  - The imported snapshot observation keeps the alert's chunk-relative seconds. A verified start set on
    `PRT-SNAP-*` or `PRT-CLIP-*` would have placed chunk seconds on a wall clock.
  - `db_manager.update_source_metadata` now refuses a recorded start for these records (a location is still
    allowed). Settings (the source editor and align-by-sound) shows the refusal as an error.
  - Files: `storage/db_manager.py`, `ui/pages/settings.py`, new `tests/test_prt_start_guard.py` (2 tests). Backup
    `backup_prt_start_guard_20261129_205242`. Check: 9 OK (with `test_xtime_av_alignment`).

## SESSION 2026-11-30 (Claude Code): design and browser-QA tooling, read-only audit
- State: nothing changed after 2026-11-29 20:56 except `evaluation/find_benchmark/` (generate.py, evaluate.py,
  __init__.py), the partial work of the FIND benchmark agent, which stopped with the previous session. There is no
  dataset under `outputs/benchmarks/`, no README and no test. **Status: INCOMPLETE; not verified, not used.**
- Candidate repositories, shallow-cloned for inspection only into `<USER_HOME>/trace-ai-tools/quarantine/`
  (outside the project; nothing executed, nothing installed):
  - NVIDIA/SkillSpector@aadffa3, Leonxlnx/taste-skill@952435f, vercel-labs/agent-skills@5a37a63,
    Leonxlnx/imagegen-skills@beb16b0, microsoft/playwright-cli@dc5f4d5, VoltAgent/awesome-design-md@fcc7028,
    DietrichGebert/ponytail@ebd8654, thedotmack/claude-mem@a9db4e0.
- Environment: Node 24.19 / npm 11.17 (meets Playwright CLI's Node >= 20); git 2.55; Python 3.11 (project) and 3.14.
  No Python 3.13, no uv, Docker or WSL.
- SkillSpector 2.13.7 (Apache-2.0) requires Python 3.12-3.15, but `yara-python` has wheels only for 3.12/3.13, so 3.14
  would need a C toolchain build. **Needs a Python 3.13 install (system-level): owner decision.** It also pulls a
  large dependency set (langgraph, boto3, openai, ...); static scans run without any LLM or API key (`--no-llm`).
- Manual pre-screen (static reading; NOT a substitute for SkillSpector):
  - `web-design-guidelines` (Vercel): 2 Markdown files; rules are bundled ("Do not fetch rules from the network").
    Low risk.
  - `design-taste-frontend` (taste-skill): SKILL.md plus optional JS assets. `backgrounds/check.mjs` spawns local
    processes and fetches 127.0.0.1; `fx-map/bake.mjs` calls the public Overpass API. These are optional helpers, not
    needed for TRACE-AI. Needs a SkillSpector scan.
  - `imagegen-frontend-web`, `image-to-code`, `brandkit`: Markdown only, no API keys. They assume an image-generation
    tool, which this Claude Code environment does not have, so their value here is limited.
  - `playwright-cli` (Microsoft, Apache-2.0, 0.1.25): CLI plus skill (installs to `.claude/skills`); `npm -g` by
    default. A local install in the tools folder is preferred.
  - Ponytail: a terse "lazy senior dev" persona with hooks that change agent behaviour globally; conflicts with the
    ledger and honest-reporting rules. **Recommendation: do not install.**
  - Claude-Mem: a background worker and hooks recording all sessions to `~/.claude-mem`, with anonymous telemetry on
    by default. Case details could be captured. **Recommendation: do not install** (the ledger and handover already
    hold project memory).
  - FreeLLMAPI and Agent Reach: not installed, per instruction.
- **Owner decisions 2026-11-30:**
  - Install Python 3.13 for SkillSpector.
  - Install Playwright locally and drive the existing Chrome.
  - Install the adapted Playwright skill.
  - Install only the two image skills that scanned SAFE.
- **Installed tools**, all outside the project, under `<USER_HOME>/trace-ai-tools/`:
  - Python 3.13.17, per-user (`%LOCALAPPDATA%/Programs/Python/Python313`). Authenticode signature: Valid, Python
    Software Foundation. No PATH, launcher or association changes; the project's 3.11 `.venv` is untouched.
  - SkillSpector 2.13.7 in `skillspector-venv` (from the pinned clone; offline `--no-llm` scans; no API keys).
  - `@playwright/cli` 0.1.25 local in `playwright/` (with playwright-core 1.66.0-alpha-2026-11-18). No browser
    downloaded; it drives the installed Chrome.
- **SkillSpector results** (reports in `<USER_HOME>/trace-ai-tools/scan-reports/`):

  | Skill | Score | Verdict | Decision |
  |---|---|---|---|
  | web-design-guidelines | 0 | SAFE | **installed** |
  | image-to-code | 0 | SAFE | **installed** |
  | brandkit | 0 | SAFE | **installed** |
  | imagegen-frontend-web | 45 | CAUTION | not installed (the 3 HIGH are false positives on "OUTPUT RULE" headings; the owner chose the SAFE ones only) |
  | playwright-cli (original) | 80 | DO_NOT_INSTALL | not installed as is |
  | playwright-cli (TRACE-AI adapted) | 50 | CAUTION | **installed** (owner approval) |
  | design-taste-frontend | 100 | CRITICAL, DO_NOT_INSTALL | **NOT installed**: 45 HIGH, including 18 prompt-injection matches in bundled HTML assets and a YARA match in `assets/ui/cards.html`; needs an explicit owner decision |

  - Adapted playwright-cli: `pr-attachments.md` (GitHub screenshot uploads) is removed. A binding TRACE-AI header
    allows localhost only, on clones or test data, with isolated in-memory sessions; never attach to the user's
    browser; never upload; screenshots only under `outputs/qa_screenshots/`; existing Chrome. The remaining HIGH is
    the storage-state security-notes false positive.
  - Installed skills are identical in `.claude/skills` and `.agents/skills` (25 each). Claude Code discovery
    confirmed (listed in session); Antigravity discovery unverified.
- **Browser QA**:
  - Setup: TRACE-AI served from data clone `qa1` (0 references to the real project) on 127.0.0.1:8599. The capture
    script `<USER_HOME>/trace-ai-tools/qa/capture.mjs` uses Playwright with Chrome in a fresh in-memory context:
    select a case on the Hub, visit 13 pages through the sidebar, desktop 1440x900 and mobile 390x844.
  - Screenshots: `outputs/qa_screenshots/baseline/` (26) and `outputs/qa_screenshots/after_batch1/` (26).
  - Baseline defects found:
    1. INVESTIGATE sidebar group names truncated ("INVESTIGATE — 1 · Case & Evide…");
    2. 13 pages hidden behind "View 13 more";
    3. Streamlit "Deploy" button visible;
    4. on mobile the expanded sidebar covered the page, so case selection failed;
    5. the dashboard's 7 metrics in one row had every label truncated;
    6. PROTECT's 7 tabs overflowed, hiding the Alert Centre;
    7. PROTECT's red "ACTIVE SECURITY ALERT — OPERATOR ATTENTION REQUIRED" banner was raised by simulation-only
       alerts;
    8. a clipped empty element below the toolbar on every page;
    9. a white strip at the top of the empty graph frame;
    10. a video source error (`/media/...mp4` missing in the clone).
  - **UI batch 1** (presentation only, no processing logic) fixed 1-7:
    - short readable group names ("Investigate · Case & Evidence" ... "Investigate · Review & Reports");
    - `st.navigation(expanded=True)`; `initial_sidebar_state="auto"`; `client.toolbarMode = "minimal"` (XSRF still
      enabled);
    - dashboard metrics in 4 + 3 columns;
    - PROTECT tabs "Visual: Feeds" ... "Alert Centre", "Notifications";
    - a sandbox-only banner reads "SIMULATION ALERTS AWAITING ACKNOWLEDGEMENT — SANDBOX, NOT A LIVE INCIDENT" with no
      chime.
  - Files: `app.py`, `.streamlit/config.toml`, `ui/pages/dashboard.py`, `ui/pages/protect_workspace.py`. Backup
    `backup_ui_batch1_20261130_171100`.
  - Verified in the browser (after screenshots, mobile case selection now works) and by 75 OK targeted tests (Hub,
    navigation, PROTECT page and rules, phase3c22 isolation, m14c accessibility).
  - Still open: defects 8-10; a full web-design-guidelines review of all pages; keyboard-only navigation not yet
    exercised in the browser.
- Not installed (owner instruction or recommendation): Ponytail (behaviour-changing hooks conflict with the project
  rules), Claude-Mem (session capture plus default telemetry; privacy risk), FreeLLMAPI, Agent Reach.
- Awesome Design MD (84 design-system references) was inspected as a reference only; nothing installed. Relevant
  references for a forensic console: ibm, linear.app, vercel, sentry, posthog, supabase, raycast.
- **No new specialist agent created**: the design skills plus the existing `integration-reviewer` and
  `security-reviewer` cover the need. A UI agent could be added later if UI work becomes continuous.

## SESSION 2026-11-30 (cont.): master prompt, coordinated multi-agent development
- **Coordination**: the main session is the central architecture authority. File ownership, with no overlaps:
  - `protect-intelligence` (Stage C, PROTECT four areas): `ui/pages/protect_workspace.py`, new `ui/views/protect/`,
    small UI helpers in `services/protect/{protect_engine,live_monitor}.py`, `tests/test_pro_command_centre.py`.
  - `audio-intelligence` (Stage D): new `services/audio/{speaker_segments,conversation_intel,call_analysis}.py`,
    `transcript_topics.py`, `transcript_mentions.py`, `ui/pages/audio_analysis.py`, its tests. Speaker JSON contract
    under `<outputs>/audio_speakers/`.
  - `digital-forensics` (Stage E): new `services/forensics/audio_examination.py`, `ui/pages/acoustic_forensics.py`,
    `tests/test_df_audio_examination.py`.
  - `visual-intelligence` (Stage H): `evaluation/find_benchmark/*`, `outputs/benchmarks/find_v1/`,
    `ui/pages/find_workspace.py`, `finder_engine.py` (except the shared intake functions), its tests.
  - Coordinator (Stage B): `ui/theme.py`, `ui/components.py`, `ui/components_graph/*`.
  - Later: `graph-intelligence` (Stage F, after the audio contract exists), `integration-reviewer` and
    `security-reviewer` (Stage J).
  - Every agent tests in its own copy, with targeted suites only, no installs, no schema change and no commits.
- **Stage B, UI defects 8-10 (coordinator)**: fixed, smoke-tested.
  - 8: the "clipped empty strip" was the forensic HUD bar (console title, case reference, storage notice) hidden
    under Streamlit's fixed header (container top padding 1.2rem). Padding is now 4rem in `ui/theme.py`.
  - 9: the white bar in the empty graph frame was PyVis's white Bootstrap `.card` wrapper. The injected style in
    `services/evidence_graph/visualization.py` keeps html, body, card and network dark, with no border.
  - 10: the "missing video" was not missing. 23 of 29 originals in the clone are **MPEG-4 Part 2**, which Chrome
    cannot decode ("Video source error"), a real product issue. New `ui/components.video_preview()` plays browser
    codecs (h264/vp8/vp9/av1) directly. Otherwise it plays an H.264 preview copy made once under
    `outputs/web_previews/<sha12>_<name>_web.mp4` (never next to the evidence), labelled "an H.264 copy of the
    original, which is unchanged". It is used in `forensic_check_view`, `event_review_view`, `search_view` and
    `hybrid_3d_view`. The PROTECT clip player belongs to the PROTECT agent (to switch later). `cctv_analysis` already
    converts its annotated video.
  - Files: `ui/theme.py`, `services/evidence_graph/visualization.py`, `ui/components.py`, 4 views, new
    `tests/test_ui_video_preview.py` (2 tests). Backups `backup_ui_batch2_20261130_172930`,
    `backup_video_preview_20261130_173020`.
  - Check: 38 OK (preview, graph, metrics, record navigation, accessibility). Browser re-check pending until the
    agents finish.
- **Stage B, web-design-guidelines review (shared styling)**:
  - The skill's bundled rules were verified against the pinned upstream SHA-256 after LF normalisation (the
    checkout had CRLF line endings).
  - Findings in `ui/theme.py`:
    - `transition: all` at 4 sites (now explicit property lists);
    - no `:focus-visible` styles (now a 2px #38bdf8 ring on links, buttons, tabs, inputs, `[tabindex]` and
      sidebar-nav links);
    - no `color-scheme: dark` (added);
    - no tabular numerals for metrics and tables (added).
  - `prefers-reduced-motion` was already honoured. No `<img>` without `alt` in the shared HTML.
  - Backup `backup_ui_guidelines_20261130_173227`.
  - Remaining for Stage I (pages owned by agents now): "..." vs "…" in loading text; button label casing
    consistency; inline error next-step wording. Browser keyboard-only pass deferred until the agents finish.
- **Stage D, audio intelligence (by `audio-intelligence`; verified by the coordinator)**: implemented, integrated (Audio
  page "Investigative call analysis"), smoke-tested. **Baseline: not validated on real speech.**
  - New `services/audio/speaker_segments.py`:
    - Anonymous speaker turns per recording. Channel mode when channels carry separate activity; otherwise a
      baseline of numpy MFCC features, k-means and a silhouette stopping rule ("Speaker A/B" per recording only).
    - Contract `<outputs>/audio_speakers/<source_id>.json`: `source_id`, `case_id`, `sha256`, `mode`, `method`,
      `version` "aud-spk-baseline-1", `segments[{start, end, speaker, channel, confidence: null}]`,
      `speakers[{label, channel, total_s, mean_embedding(38)}]`, `limitations`.
    - `compare_speakers(case_id)` gives cosine similarity within one case only, labelled "similarity measurement, not
      identity". "High similarity, needs review" at 0.98 or above (cut-off not calibrated).
  - New `conversation_intel.py`: rule and lexicon NER (person after cue words, location, organisation, vehicle and
    plate, phone, time/date), topics (frequent terms and a lexicon), important statements, heuristic co-reference,
    repeated entities across the case. Every finding carries source, observation, start, end, excerpt and method.
  - New `call_analysis.py`: the ordered workflow (Gatekeeper `CALL_ANALYSIS`, hash before and after, channels,
    transcription with channel awareness, translation, speakers, intelligence, a template summary that cites segment
    timestamps). Report `<outputs>/call_analysis/<source_id>_<ts>.json`; audit entry.
  - `transcript_topics.py` and `transcript_mentions.py` extended (lexicon topics, spoken time expressions).
  - Files: the above, `ui/pages/audio_analysis.py` (new expander; existing keys unchanged), 3 new test files
    (18 tests). Backup `backup_audio_intel_20261130_172932`.
  - Checks: agent 39 OK; coordinator re-run 30 OK (new suites, channel transcription, m7 speech provenance, spoken
    terms).
  - Limitations: overlapping speech is not resolved; turn boundaries ±0.75 s; names only after cue words; no
    real-speech accuracy measured; Silero path only smoke-run (tests use the energy VAD fallback).
- **Stage H, FIND benchmark and FIND page (by `visual-intelligence`; verified by the coordinator)**: implemented,
  integrated, smoke-tested.
  - Benchmark `outputs/benchmarks/find_v1/` (SYNTHETIC, seed 20261129, 11 clips at 640x360, 12 fps):
    - per-frame ground truth (boxes, visibility, occlusion, lighting, size), manifest with SHA-256 per clip, README;
    - deterministic; not registered in any database or case;
    - evaluator `evaluation/find_benchmark/evaluate.py` (precision/recall@IoU 0.5, first/last-seen error, recall by
      condition, tracker option).
  - **BENCHMARKED on synthetic data, not real-world validated** (YOLOv8n, every 5th frame, conf 0.25):

    | Tracker | P | R | FP | Extra track IDs | Time |
    |---|---|---|---|---|---|
    | ByteTrack (default) | 0.963 | 0.440 | 6 | 2 | 36 s |
    | BoT-SORT | 1.000 | 0.496 | 0 | 4 | 41 s |
    | OC-SORT | 0.963 | 0.443 | 6 | 2 | 43 s |

    - ByteTrack recall: normal light 0.55, low light 0.36, backlight 0.23.
    - The drawn suitcase and backpack are never detected (a synthetic-shape gap, not a FIND defect).
    - Person targets are cut-outs from `bus.jpg`, biased towards detection.
    - Peak VRAM 66 MB. 13/13 query mappings correct.
    - The default tracker stays ByteTrack until real labelled footage is tested.
  - `finder_engine.search_object_in_video(tracker=...)`; new `describe_query()`, so the preview and the search cannot
    disagree.
  - FIND page:
    - Steps 1-4, with an explainer separating detection, anonymous tracking and identity retrieval (not performed).
    - A live "Query interpretation (before searching)" note and a pre-search summary.
    - A crop gallery with source details; search history under step 4.
    - Fixed: tapping a suggestion chip after the first render did not update the query box.
  - Files: `evaluation/find_benchmark/*`, `services/find/finder_engine.py`, `ui/pages/find_workspace.py`, new
    `tests/test_find_benchmark.py` (10 tests) and `tests/test_find_ui_workflow.py` (6 tests). Backup
    `backup_find_stage_h_20261130_173010`.
  - Checks: agent 67 OK; coordinator re-run 52 OK (benchmark, UI workflow, phase3a, query normalisation, case
    scope, find import, record navigation).
  - Limitations: tracking is measured as fragmentation only (no HOTA/IDF1); small sample; FIND has no review buttons
    of its own (review happens after "Send to an investigation").
- **Stage C, PROTECT command centre (by `protect-intelligence`; verified by the coordinator)**: implemented,
  integrated, smoke-tested. No browser check yet.
  - `ui/pages/protect_workspace.py` is now a thin shell (178 lines) over the new `ui/views/protect/` package
    (`common`, `monitor`, `configure`, `alerts`, `intelligence`).
  - Layout: a LIVE / RECORDED selector on top, then the banner (simulation-only alerts never chime) and the
    opened-alert card, then four areas with **MONITOR** as the default, CONFIGURE, ALERTS & RESPONSE and INTELLIGENCE.
  - MONITOR: camera wall (kind, connection status, stream health, masked URL, last test frame kept in memory or the
    latest alert snapshot), important alerts, recent passes and detections, quick links.
  - RECORDED: the active case's CCTV (Gatekeeper check `PROTECT_RECORDED_REPLAY`, replayed in the sandbox on
    `CAM-SIM-CASE`) plus existing simulation footage.
  - LIVE: guided "Add live camera" (password field, never echoed or kept), test connection, add to wall, start/stop
    bounded monitoring while the page is open, collapsed advanced settings.
  - Engine additions in `protect_engine.py`: `tcp_reachable`, `classify_connection`, `probe_camera_connection`,
    status constants (Connected, Connecting, Disconnected, Authentication failed, Stream unavailable, Unsupported
    stream, "Unavailable (cause unknown)").
  - CONFIGURE: cameras (masked), the existing rule form, zones (overlay on a display copy), schedules, camera groups
    and alert preferences (stored in `<PROTECT_DIR>/command_centre_settings.json`; no schema change).
  - ALERTS & RESPONSE: original times with the "PROTECT pass wall clock, unverified" basis; detector score or "none
    (rule-based alert)"; acknowledge, review, resolve, false positive, escalate and notes under a self-declared
    reviewer; import to case; on-demand snapshot hash verification; incident history; local notification log.
  - INTELLIGENCE: Visual / Audio ("live audio not implemented") / Network & Graph.
  - False claims removed: clip extraction from an unrelated video; a hard-coded "SHA-256 HASH VERIFIED" badge; a
    pre-filled "breach confirmed" escalation reason.
  - Files: as above, plus new `tests/test_pro_command_centre.py` (12 tests). Backup
    `backup_protect_cc_20261130_173215`.
- **C2 storage defect fixed (found by the PROTECT agent)**:
  - `create_protect_alert`, the two notification backfills and `record_protect_notification`'s default stored live
    notifications as `DELIVERED` although nothing is sent. New rows are now `LOGGED_LOCAL` (simulation stays
    `SIMULATED`).
  - The table DDL default is not changed (no schema change). Existing rows stored as `DELIVERED` are kept as data,
    and PROTECT displays them as "nothing was sent".
  - File: `storage/db_manager.py`. Backup `backup_c2_delivered_20261130_175313`. One assertion in
    `test_pro_command_centre` was updated to the fixed state.
  - Check: coordinator re-run of 10 PROTECT and related suites: 74 run, 73 OK before the assertion update; then 12/12
    OK for the command-centre suite.

## SESSION 2026-12-01 (Claude Code): resumption after the usage limit
- **State recovered.**
  - Changes since 2026-11-30 17:53:
    - partial work of the two interrupted agents;
    - **Antigravity's Evidence Upload package (not previously in this ledger)**: `services/upload_integrity/`
      (`digital_forensics_workflow.py`, `standard_export_check.py`, `advanced_source_integrity.py`, `store.py`),
      `ui/pages/evidence_upload.py`, `tests/test_evidence_upload_cctv_integrity.py` (6 tests), backup
      `backup_evidence_upload_20261130`. **Preserved untouched by the coordinator.**
  - `storage/db_manager.py` is unchanged since the C2 fix: 3 `LOGGED_LOCAL` writes present, no schema change.
  - ESC-50 under `datasets/esc50` dates from 2026-11-24 (earlier sessions); no new download occurred.
- **Antigravity package verification**: its suite plus the intake and scoping suites gave 38 run, 37 OK, 1 failure.
  - The failure: `test_phase3c2_scoping` expected exactly 3 file uploaders after case selection. Antigravity added a
    4th, the Standard Export reference-profile JSON uploader, which is not an evidence intake.
  - **Corrected test**: it now checks the 3 *evidence* uploaders by label. The case-isolation part (0 uploaders
    without a case) is unchanged. The old expectation encoded layout, not the isolation property. Backup
    `backup_test_upload_count_20261201_162210`. Re-run: 16/16 OK.
- **Stage E, audio digital forensics (by `digital-forensics`, resumed; verified by the coordinator)**: implemented,
  integrated (workstation "Advanced acoustic forensics", section "Audio integrity examination"), smoke-tested.
  - New `services/forensics/audio_examination.py`: `examine_audio(source_id, case_id, reference_source_id=None)`.
    - Order: Gatekeeper first; SHA-256 before and after (a mismatch goes to `escalate_hash_mismatch`).
    - Checks:
      - container, codec and metadata (declared vs decoded duration);
      - sample-level jumps and DC steps;
      - noise-floor steps in non-speech regions (Silero VAD);
      - spectral-shape and band-limit changes;
      - exact-zero runs in audible audio;
      - duplicated segments (fingerprint correlation confirmed on the waveform).
    - Not examined, stated explicitly: ENF; replay, synthetic speech and voice conversion (no model, no score); AV
      offset without a chosen reference.
    - Canonical assessments (NO_ANOMALY / POTENTIAL_TAMPERING / HIGH_CONCERN / INCONCLUSIVE). A steady band limit,
      codec or bitrate produces info findings only.
    - Report `<outputs>/audio_examinations/<source>_<ts>.json`; audit entry; custody event `AUDIO_EXAMINED`;
      append-only reviewer notes (self-declared).
  - Synthetic results:
    - splice: HIGH_CONCERN, boundaries located at 3.99-4.01 s and 5.99-6.01 s;
    - copied segment: POTENTIAL, both copies located;
    - telephone-band mu-law: NO_ANOMALY;
    - clean recording: NO_ANOMALY; short or silent: INCONCLUSIVE.
  - ESC-50 false-alarm pass (read-only): 280 clips; 20 INCONCLUSIVE, 255 NO_ANOMALY, 5 POTENTIAL, 0 HIGH (5 of 260
    examinable, 1.9 %).
    - **Caveat**: the thresholds were tuned on this same set, so this is not an independent false-alarm rate.
    - The clips are not guaranteed unedited.
    - Detection rate on real tampering: UNKNOWN (no labelled set).
  - Files: the module, `ui/pages/acoustic_forensics.py` (sound-event part moved into `_render_sound_events`; keys
    unchanged), new `tests/test_df_audio_examination.py` (8 tests). Backup `backup_audio_exam_20261130_172931`.
  - Checks: agent 25 OK (1 skipped); coordinator re-run 25 OK (1 skipped).
  - Limitations: boundaries closer than about 0.75 s are not separated; repeats under 1 s are not searched; mono
    downmix; cross-faded or re-recorded edits may leave no trace.
- **Stage F, anonymous communication intelligence (by `graph-intelligence`, resumed; verified by the coordinator)**:
  implemented, integrated (graph build, "Communication network" tab, inspector, Audio page vocabulary suggestions),
  smoke-tested.
  - New node: anonymous speaker per recording `spk:<source>:<label>` (ESTIMATED, Pending, "not a person").
  - Entities reuse "Spoken term": pattern kinds reuse `mention:`; rule kinds (names after a cue, places,
    organisations, vehicles, spoken times) use `ent:<kind>:<value>`.
  - Relations:
    - `SPOKEN_IN` (speaker to recording, derived, navigation only);
    - `SPOKEN_BY` (segment to speaker by time overlap, AI proposal, Pending, ESTIMATED);
    - `MENTIONS` reused (segment to entity);
    - `POSSIBLY_SAME_VOICE` (speaker to speaker across recordings of the SAME case only, AI proposal, Pending,
      INFERRED, confidence = measured cosine shown as "cos 0.999", "similarity measurement, not identity;
      uncalibrated").
  - The threshold for creating similarity links is cosine >= 0.98, the audio module's uncalibrated review flag.
    Approval never changes the class (tested).
  - Chain RECORDING -> SPEAKER -> SEGMENT -> ENTITY -> EVENT tested.
  - Inputs: speaker files, the latest call report per recording, similarity pairs. All are case-scoped and
    fingerprinted. A speaker file is accepted only if it names the case's recording and its SHA-256 matches the
    registered file; rejects become broken references.
  - `communication_network(G)` feeds the new tab. The inspector lists segment times with "Open on the Audio page".
  - `vocabulary.suggest_terms()`: the investigator ticks and adds terms; nothing is auto-applied.
  - Performance: segment-to-turn linking cut from 4.3 s to 0.04 s for 2,000 x 2,000 (synthetic).
  - Files: `services/evidence_graph/{schema,engine,analysis,vocabulary}.py`, `ui/components_graph/cytoscape_viewer.py`,
    `ui/pages/evidence_graph.py`, `ui/pages/audio_analysis.py` (one collapsed section), both `graph-contract.md`,
    new `tests/test_grf_anonymous_comms.py` (11 tests). Backup `backup_grf_comms_20261130_175434`.
  - Checks: agent 108 OK; coordinator re-run of all 10 graph and related suites: **110 OK**.
  - Limitations:
    - MFCC-cosine voice similarity barely separates speakers (not validated on real speech);
    - SPOKEN_BY has no review workflow;
    - speaker and term nodes have no time attribute (the time filter hides them);
    - no contradiction rule for voice links;
    - a heard term can appear twice in one edge case.
- **Implementation frozen 2026-12-01.** Next: browser pass, integration and security review, full regression.

## 2026-12-01 - Verification phase after the freeze: reviews, review fixes, browser pass, final regression (coordinator)

### Reviews (read-only agents, after the 2026-12-01 freeze)
- `integration-reviewer` and `security-reviewer` both covered all of Stage B-H plus Antigravity's Evidence Upload
  package. Both confirmed the same top problem: Evidence Upload Options A/B/C kept examining a file the Gatekeeper
  had refused (quarantine or SHA-256 mismatch).
- Confirmed as wired:
  - PROTECT four areas and the LIVE/RECORDED selector;
  - probe and health helpers used;
  - RTSP only in PROTECT;
  - audio -> graph file contract (paths and keys match; case and SHA checked);
  - Communication network tab;
  - FIND SHOP blocked and ByteTrack default;
  - Evidence Upload goes through `register_upload` -> `ingest_evidence` (no duplicate intake);
  - no dead routes;
  - no external delivery code (no smtp, requests, webhook or twilio);
  - Cytoscape viewer escaping;
  - `video_preview` path handling;
  - no SQL string-building in the new code.

### Review fixes (coordinator; backup `backup_review_fixes_20261201_164319`, 9 files; script `scratchpad/m0/review_fixes.py`)
- `services/upload_integrity/digital_forensics_workflow.py` (Option A): when the Gatekeeper refuses, the workflow stops
  after Protocol 1. The Gatekeeper's own SHA-256 check escalates a mismatch to quarantine. P2 is recorded as
  "Not run", no workstation runs, the outcome is FAILED_MANDATORY_PROTOCOL and the record is still saved with
  custody. The tail of the function moved into a local `_finish()`; its behaviour is otherwise unchanged.
- `standard_export_check.py` (Option B) and `advanced_source_integrity.py` (Option C): `authorize_operation` is
  called first and raises "Gatekeeper refused ..."; the upload runner and the workbench already show it as a warning.
- `storage/db_manager.py`: the escalation timer wrote `delivery_status='DELIVERED'` (C2 breach missed on 11-30); it
  now writes SIMULATED / LOGGED_LOCAL. Not changed:
  - the DDL column DEFAULT 'DELIVERED' (line 617): changing it needs a schema migration, which is not approved; no
    insert relies on it any more;
  - `protect_acknowledgements.action_taken='DELIVERED'` (line 2992): this is the acknowledgement lifecycle state that
    line 3289 moves to READ, not a notification delivery status.
- `ui/views/protect/alerts.py`:
  - alerts are no longer marked read while rendering, because `st.tabs` renders every tab and so marked unopened
    alerts read; there is now a "Mark as read" button inside the card;
  - the clip player uses `video_preview`, because PROTECT clips are mp4v.
- `ui/views/workstation_view.py`: the original-recording player uses `video_preview`.
- `services/evidence_graph/visualization.py`: PyVis node `title` is HTML-escaped (`import html as _html`), because
  the PyVis popup uses innerHTML when a title contains "href".
- `ui/pages/acoustic_forensics.py`: reviewer notes are shown with `st.text`, not markdown.
- `ui/pages/evidence_upload.py`: an uploaded baseline or reference-profile JSON must be an object.
- New `tests/test_review_fixes_20261201.py` (4 tests):
  - Option A stops after a refusal and the source is QUARANTINED;
  - Options B and C raise;
  - escalation notification is LOGGED_LOCAL;
  - PyVis title escaped.
- Correction to my own new test before its first pass: PyVis JSON-encodes '&' as \u0026, so the assertion accepts
  both forms.
- Targeted run on clone `rf1`: **81 tests OK**. The suites were review fixes, Evidence Upload A/B/C, PROTECT command
  centre, video preview, audio examination, M14c accessibility, 3c2 scoping, evidence graph and GRF comms.

### Browser verification (adapted Playwright skill: installed Chrome, isolated in-memory contexts, data clone `qa2` on 127.0.0.1:8599, nothing uploaded anywhere)
- Scripts: `<USER_HOME>/trace-ai-tools/qa/{final.mjs,final_wf.mjs,final_audio.mjs,mobile_probe.mjs}`.
- Screenshots and JSON: `outputs/qa_screenshots/{final_after,final_after_workflows,final_after_audio}/`. Before
  screenshots: `outputs/qa_screenshots/baseline/`. Side-by-side comparisons:
  `outputs/qa_screenshots/final_after/compare_*.png`.
- All 23 routes, desktop 1440x900 and mobile 390x844 (46 loads), with a case selected: **0 Streamlit exceptions, 0 px
  horizontal overflow**.
- PROTECT:
  - MONITOR, CONFIGURE, ALERTS & RESPONSE and INTELLIGENCE all render;
  - the LIVE mode switch shows the "not validated on physical cameras" caption;
  - the alert clip did not play before the fix (MEDIA_ERR_SRC_NOT_SUPPORTED, mp4v); after the fix it **plays**
    (1280x720 H.264 copy, currentTime advanced).
  - CCTV analysis and workstation videos play.
- Keyboard only:
  - Tab order: "Skip to main content", then the 23 sidebar links, then the main content (case box, create-case
    form, launch buttons); **every stop had a visible focus ring**;
  - Enter on "Investigation dashboard" (5 Tabs) opened `/dashboard`.
- Empty and error states: 10 pages with no case selected rendered their no-case state without exceptions. An unknown
  route returned to the Hub. Call analysis on a recording without an audio track showed "has no audio track", with
  no crash. The loading state was captured.
- Audio workspace success path:
  - Input: a 20 s two-voice WAV made offline with Windows System.Speech (fictional text; voices David and Zira),
    uploaded into the clone's case INV-2026-HQ-0941.
  - Call analysis ran in 7 s with Whisper tiny (base requested, only tiny installed):
    - 9 segments;
    - 2 anonymous speakers (baseline clustering, unvalidated);
    - ranked statements with entities (location "Northgate", time "9.30 tonight", vehicle "blue van");
    - topics;
    - all six report tabs.
  - The Evidence graph then showed the recording -> Speaker A/B -> segments -> terms chain. The vocabulary
    suggestions and the Communication network tab rendered.
  - This shows the integration works; it is not a measure of diarization or ASR quality (synthetic voices).
- Found and left open: at phone width the sidebar stays open (300 of 390 px) after a nav tap and covers the page until
  closed. Streamlit has no supported call to close it.

### Regression
- `final18` (code before the review fixes): 651 tests, 647 passed, 0 failed, 0 errors, 4 skipped.
- **`final19` (current code, fresh data clone `final19`, 2026-12-01 16:59-17:17): Ran 655 tests in 1024 s: 651
  passed, 0 failed, 0 errors, 4 skipped (OK).**
  - Skips: the 4 known fixture skips (Mixkit and other test videos not on disk).
  - Python warnings: 0 Deprecation/User/Future/Runtime.
  - Log noise: 436 Streamlit "missing ScriptRunContext" bare-mode lines (harmless). FFmpeg "moov atom not found" comes
    from tests that open broken files on purpose (`test_pro_rtsp_robustness`).
  - The two exit-127 notices from the QA servers came from stopping them on purpose; they are not failures.
  - Log: `scratchpad/p3c22/suite_final19.log`.

### Stability and acceptance status (2026-12-01)
- Implemented, integrated, independently tested and browser verified: everything listed above. The full regression
  is green on current code.
- Benchmarked on synthetic data only: FIND trackers (find_v1); audio forensics thresholds on ESC-50 (tuned on the same
  set). Nothing is real-world validated. No physical camera has been tested.
- Open review findings, not fixed (all reported; none breaks a test):
  1. Option A P2 runs a second, synchronous 11-test examination beside the one `register_upload` queues. It bypasses
     the examination job queue and `DuplicateJobError`, and sets `context_ref` to the camera id.
  2. Audio examinations (`outputs/audio_examinations/`) and upload examinations
     (`outputs/upload_examinations/`) are not shown in the Evidence Library, the graph or reports.
  3. Speaker-file SHA check fails open:
     - `engine.py:301-305` accepts a file with no sha256 or case_id;
     - `compare_speakers` has no SHA check;
     - unregistered sources skip the Gatekeeper.
  4. `store.py:91-103` swallows custody-write failures.
  5. Option C marks a profile "verified" when it merely has a provenance string; the JSON bytes are not hashed or kept.
  6. RTSP:
     - a URL typed without a scheme (`user:pw@host`) is not masked;
     - the raw URL and password stay in session_state;
     - plaintext URL storage awaits the owner.
  7. Acoustic `reviewer_notes` is overwritten and the audit omits the note and reviewer (`db_manager.py:2299`).
  8. Cross-case leftovers:
     - `_tmp_doc_frames` is never deleted;
     - `evidence_graph_latest.html` is shared between cases.
  9. The PROTECT CONFIGURE camera form may write camera A's fields onto camera B after switching (keyed widgets in a
     form). Suspected, not reproduced.
  10. The server listens on all interfaces (KI-25). `address = "127.0.0.1"` is one line, but it changes LAN access, so
      it is the owner's call.
  11. `requirements.txt`:
      - `streamlit>=1.35.0` is too low (the code needs `st.tabs(default=)`; 1.67 is installed);
      - `pillow>=10.0.0` contradicts its own CVE comment.
  12. `video_preview` re-hashes the whole file on every rerun (performance).
  13. Mobile sidebar stays open after navigation.
  14. `ui/pages/media_authenticity.py` is still an orphan page (retirement awaits the owner).

### Owner approvals 2026-12-01 (FIND benchmark task)
- CLIP/SigLIP evaluation in a SEPARATE venv: `<USER_HOME>/trace-ai-tools/clip-eval-venv`.
  - Built from base Python 3.11; reads the project's torch through a read-only `.pth` entry.
  - Its own packages: open_clip_torch 3.2.0, timm 1.0.31, ftfy, regex, safetensors.
  - Weights in `<USER_HOME>/trace-ai-tools/clip-eval-models` (1.4 GB): ViT-B-32 openai (MIT), ViT-B-16-SigLIP
    webli (Apache-2.0).
  - The project `.venv` is unchanged. Nothing is integrated into FIND.
- Benchmark data: local only (coco128, Market-1501), no downloads.
- `find_v2` was given to the `visual-intelligence` agent at 17:20; see the next entry for its verified results.

---

### Post-Cleanup Verification, Phase 2 3D Kinematics/Continuity, & `find_v2` Recovery (2026-12-01)

#### 1. Phase 1 Demo-Data Cleanup & Acceptance Verification (Issues A, B, C)
- Verified live SQLite databases after cleanup without altering data (`integrity_check = ok`, `foreign_key_check = 0 violations` across all 4 DBs):
  - `investigations = 0`, `evidence_sources = 0`, `protect_alerts = 0`, `protect_notifications = 0`
  - Intentional simulation fixtures preserved: `protect_cameras = 1` (`CAM-SIM-01`, `sim://cctv-channel-1`, `is_live = 0`), `protect_rules = 1` (`RULE-SIM-01`, `ZONE_INTRUSION`)
  - Preserved history/files: `find_searches = 29`, `find_footage = 7`, `find_sessions = 246`, `audit_logs = 1997`, `chain_of_custody_events = 42`, `gatekeeper_decisions = 18`, `uploads/` = 29 files.
- Verified Issue A in isolated clone `dc1`: `source_id='50cc45dd49ff'` is present in `evidence_sources` (`sha_match=True`), with uploaded clip visible in Evidence Library after Streamlit rerun completion.
- Verified Issue B & C in browser against isolated clone (`dc1`):
  - PDF report `Forensic_Report_QA-P1-001_20261201_181320.pdf` downloaded cleanly (`10,256` bytes, `%PDF-`).
  - Hybrid 3D reconstruction compiled and played `RECON-C9A98CFAE7.glb` (`934,388` bytes) in Three.js (`0.0s / 16.5s` -> `2.2s / 16.5s`).

#### 2. Phase 2 3D Reconstruction Kinematics, Continuity & Viewer Improvements
- Backup created before editing: `backup_phase2_3d_20261201/`.
- **`services/reconstruction/narrative_parser.py`**: Longest-first `_LOCATION_KEYWORDS` (`rear door`, `back door`, `back entrance`, `front entrance`, `front door`, `side door`), distinct `runs` action, and `last_location` / `(prev_x, prev_z)` inheritance for in-place interaction clauses (`picks_up`, `drops`, `stops`, `turns`) without explicit locations.
- **`services/reconstruction/scene_builder.py`**: Added doorway anchors (`rear door`, `back door`, `back entrance`, `main entrance`) and longest-key matching in `resolve_location_coords()`.
- **`services/reconstruction/scene_spec.py`**: Added smooth doorway entry step (`0.85m` inward) on `enters`, propagated `action` / `target_object` / `phase` on samples, and emitted explicit `props` (`HYPOTHETICAL` / `INFERRED` narrative `target_object` mentions only, placed on table surface `z = 0.80` when near table/desk).
- **`scripts/blender_compile_scene.py`**: Replaced hardcoded `3.2` speed scaling with measured Blender 5.3.0 action speeds via `_measure_cycle_speed()` (`Walk` 0.4444m / 32f, `Run` 0.6153m / 20f), added `_measure_floor_offset()` (`Idle` shoe `min_z = -0.0143m` lifted so shoes meet `z = 0`), included `env_*.glb` bounds in `VIEW_Overview`, placed `prop_backpack.glb` for explicit narrative props, pre-oriented initial yaw, applied smoothstep sub-sampling along walking legs while preserving segment visibility, added NLA blending, and restricted action clips (`pickup`, `drop`, `opendoor`, `lookaround`, `run`) strictly to `Event3D list` (`HYPOTHETICAL`/`INFERRED`).
- **`ui/components_3d/detroit_viewer.py`**: Fixed `primaryTargetNode` discovery (`ENT_` + `userData.trace_type === "entity"`) for `3rd-Person` tracking, centered camera framing on tracked avatar (`camTransition` cleared), and raised event octahedron markers (`y = 2.05`).
- **`tests/test_reconstruction_3d.py`**: Added `test_narrative_continuity_floor_contact_and_props_compile`. Live Chromium E2E playback verified (`0.0s / 16.5s` -> `2.7s / 16.5s`, `3rd-Person` active at `8.0s / 16.5s`, zero console/page errors).

#### 3. Recovered `find_v2` Real-Image Benchmark (`evaluation/find_benchmark/v2/`, `outputs/benchmarks/find_v2/`)
- Integrity & tests verified independently: `evaluation.find_benchmark.v2.build_dataset --verify` -> `OK: every manifest checksum matches` (dataset fingerprint `88d646fd7e25d62a`); `tests.test_find_benchmark_v2` -> **22/22 OK** in 16.542s.
- Scored results (`outputs/benchmarks/find_v2/results_scored.json`, `REPORT.md`, scorer `2.0.0`, status **`BENCHMARKED`** on `coco128` + `Market-1501` synthetic degradations; `REAL-WORLD VALIDATED` = not yet executed):
  - **T1 Class Queries (`coco128` original, `n = 31`):** FIND YOLOv8n mAP `0.621 [0.525, 0.699]`, P@1 `0.903`, R@10 `0.616`, MRR `0.952`, FP@10 `0.71` (degraded mAP `0.389`–`0.430`). CLIP ViT-B/32 zero-shot mAP `0.476 [0.386, 0.570]`, P@1 `0.677`, FP@10 `6.65` (delta vs FIND `-0.145 [-0.243, -0.040]`). SigLIP ViT-B/16 zero-shot text: `NOT EXECUTED` (tokenizer needs `transformers`).
  - **T1 Natural Phrasings (`n = 33`) & Negative Controls (`n = 5`):** FIND mapped `24/33` (0 substitutions, 9 `UNSUPPORTED_CLASS`), mean AP `0.321`, refused `5/5` negatives (0 results); CLIP mean AP `0.355` (always returns top-K).
  - **T2 Detection (`IoU >= 0.5, conf >= 0.25`):** Original Precision `0.725`, Recall `0.502` (small `0.211`, medium `0.552`, large `0.772`); degraded Recall `0.294`–`0.343`.
  - **T3 Re-ID (`Market-1501`, `n = 3362`):** FIND HSV histogram Rank-1 `0.024` / mAP `0.007`; CLIP ViT-B/32 Rank-1 `0.094` / mAP `0.025`; SigLIP ViT-B/16 Rank-1 `0.203` / mAP `0.063`; OSNet-x1.0 (MSMT17) Rank-1 `0.570` / mAP `0.304`.
  - **Peak VRAM (RTX 3050 4 GB):** YOLOv8n `45.2 MB`, OSNet `547.9 MB`, CLIP B/32 `778.0 MB`, SigLIP B/16 `1265.2 MB`.
  - Note: `.venv` unchanged; CLIP/SigLIP remain outside `.venv` (`<USER_HOME>/trace-ai-tools/clip-eval-venv`) and are NOT integrated into FIND.

#### 4. Full Isolated Clone Regression (`final20`) & Targeted 3D Batch (2026-12-01)
- **8-module 3D batch (post-final edit):** `.\.venv\Scripts\python.exe -m unittest tests.test_reconstruction_3d tests.test_r3d_cls_provenance tests.test_r3d_calibration_resolution tests.test_r3d_def_durable_reference tests.test_r3d_int_compare tests.test_reconstruction_and_reports tests.test_grf_reconstruction_node tests.test_p0_event_reconstruction_scoping -v` -> **Ran 49 tests in 72.348s — OK**.
- **Full isolated clone (`final20`, `unittest discover -s tests -t . -v`):** **Ran 683 tests in 1102.338s** — **670 passed**, **4 skipped** (Mixkit/required external video files not on disk), **4 failures + 5 errors** (`9` legacy fixture-dependent cases in `tests/test_platform_expansion.py` [`test_03_find_search_and_last_appearance`, `test_06_protect_alert_import_to_investigate`, `test_08_investigate_single_video_isolation`, `test_09_find_not_found_message`, `test_15_find_search_session_association`, `test_26_protect_notification_synchronization_and_incident_graph`] and `tests/test_trace_ai_2_0.py` [`test_03_coverage_gaps`, `test_04_hypothesis_lab`, `test_07_single_video_evidence_graph_isolation`], which inspect pre-cleanup demo rows `investigations[0]`, `evidence_sources`, `"INV-2026-HQ-0941"`, `"test_source"`, or `>= 3` cameras wiped during the `18:02:51` live clean-state purge).
- **Post-regression live DB check:** Re-verified all 4 live SQLite DBs (`PRAGMA integrity_check = ok`, `foreign_key_check = 0`) with unchanged row counts (`investigations=0`, `evidence_sources=0`, `protect_cameras=1`, `protect_rules=1`, `protect_alerts=0`, `protect_notifications=0`, `find_searches=29`, `find_footage=7`, `find_sessions=246`, `audit_logs=1997`, `chain_of_custody_events=42`, `gatekeeper_decisions=18`).

## 2026-12-01 - Phase 1: demo-data cleanup (coordinator; owner decisions by AskUserQuestion 2026-12-01)
- Owner decisions:
  - archive the seeded case INV-2026-HQ-0941 "OPERATION TRACE" in full;
  - remove the 4 test-leftover cases (INV-TEST-F60999, INV-AUDIT-LIVE-2026, INV-REEX-427846, INV-DOC-66DB5B);
  - remove PROTECT demo cameras CAM-LIVE-01..03 with RULE-01..03;
  - remove all 8 stored PROTECT alerts (5 simulation, 3 camera-health) with their children;
  - **keep FIND history**;
  - seed demo data only for tests;
  - demo loaders only behind a developer flag.
- Live cleanup:
  - Tool: `scripts/cleanup_demo_data.py`. Dry run by default. `--apply` needs a backup folder. Explicit id lists; one
    transaction per DB; rolls back on any FK violation; writes `cleanup_record.json` and an audit entry; never imports
    db_manager.
  - Backup `backup_demo_cleanup_db_20261201_180251/`: sqlite backup-API snapshots, all 4 integrity ok, plus raw
    .db/-wal/-shm copies and a SHA-256 MANIFEST. Restoring these files reverses the cleanup.
  - Rehearsed first on data clone `dc1`. The live dry-run plan was identical table by table to the clone's applied
    counts.
  - Removed (live):
    - 5 cases, 11 sources, 30 observations, 14 hybrid reconstructions (58 events), 8 INVESTIGATE/PROTECT
      examinations (17 findings, 88 test results);
    - 1 authenticity report (599 anomalies), 549 track points, 44 track associations, 14 track embeddings;
    - 7 lifecycle, 5 jobs, 3 acoustic events, 2 hypotheses;
    - 8 alerts, 9 notifications, 6 acks, 1 escalation, 5 review-history rows, 1 evidence package, 1 sim-footage
      record, 3 cameras, 3 rules;
    - aux DBs: 16 reconstructed events (105 event observations), 1 time anchor; 0 graph relationships matched.
  - After: 0 FK violations and integrity ok on all 4 DBs.
  - Kept:
    - CAM-SIM-01 + RULE-SIM-01 (RECORDED mode);
    - FIND history (29 searches, 7 footage records, 246 sessions, 10 FIND examinations);
    - audit_logs (1 996 + cleanup entry #1997; log 1975 present), 42 custody events, 18 gatekeeper decisions (audit
      records, no FKs);
    - camera_transitions and gt_appearances;
    - all rows tied to sources outside these cases (pending dangling-reference decision);
    - **every file**: no file moved or deleted. `uploads/` still has 29 files, including 5 of the owner's WhatsApp
      recordings.
    - `outputs/blender_demo/human_civilian.glb` is the REQUIRED character asset of every reconstruction, despite the
      folder name.
- Code (backup `backup_demo_cleanup_code_20261201_173341`; patch `scratchpad/m0/demo_flags_patch.py`):
  - `storage/db_manager.py`: `_seed_demo_fixtures()`. The migration 6 demo case and the migration 7 demo cameras/rules
    are seeded only when `TRACE_AI_SEED_DEMO_FIXTURES=1`. Schema and migration order are unchanged. Migration 11
    still creates CAM-SIM-01 + RULE-SIM-01.
  - `tests/helpers.py`: sets `TRACE_AI_SEED_DEMO_FIXTURES=1` and `TRACE_AI_DEV_TOOLS=1` for the test environment. No
    test expectation changed.
  - `ui/views/hybrid_3d_view.py` ("Load 9-Step Room Demonstration") and `ui/pages/settings.py` (archived sample
    loader): shown only with `TRACE_AI_DEV_TOOLS=1`.
  - New `tests/test_demo_data_cleanup.py` (5 tests):
    - a fresh install has no case, source or alert, and only CAM-SIM-01/RULE-SIM-01;
    - the test environment still gets its fixtures;
    - both loaders are hidden without the flag and shown with it;
    - cleanup script: the dry run changes nothing; `--apply` without a backup is refused; apply removes only targets,
      keeps another case, has 0 FKs, writes 1 audit entry and the JSON record.
- Verification:
  - Full regression **`final20`: Ran 660, 656 passed, 0 failed, 0 errors, 4 skipped (known fixture skips)**.
  - Browser on the cleaned clone `dc1` (flags unset; `outputs/qa_screenshots/{phase1_flow,phase1_flow_journey*,phase1_flow_3d2,phase1_clean_all}/`):
    - first launch: 0 case options; all counts 0; accurate empty states; PROTECT alert centre 0; Settings sample
      loader hidden;
    - new-user journey: create case, upload CCTV (dashboard EVIDENCE 1), graph 3 nodes / 2 relationships, PDF report
      generated, 3D narrative -> GLB compiled in 17 s -> viewer loaded (events HYPOTHETICAL / Pending, demo loader
      hidden), PROTECT LIVE add camera (closed port) -> on the wall, no password in the page;
    - all 23 routes desktop + mobile: 0 exceptions, 0 overflow, keyboard focus visible.
- Open (not caused by this phase):
  - `evidence_graph` logs "graph input _case_protect_alerts unavailable: no such column: investigation_id" on every
    build. It was already in the 12-01 QA logs: PROTECT alerts are not read by that graph input.
  - The Hub's empty text says "Open a new case on the Evidence upload page" while the Hub itself has the create form
    (copy only).
- Phase 2 (3D animation) not started.
- `find_v2` agent stopped at the usage limit (partial files in `evaluation/find_benchmark/v2/`,
  `outputs/benchmarks/find_v2/`); resumable, results unverified.

## 2026-12-02 - Future Vision & SENTINEL section (coordinator)
- Sources read in full:
  - `MASTER.pdf` (33 pages; page 33 contains only the "Cross-cutting implementation specifications / Advanced CCTV
    configuration checklist" heading, with no body in the PDF; that checklist content is on page 22);
  - `TRACE_AI_MASTER_FUTURE_SCOPE_COMPLETE_v4.pdf` (45 pages incl. appendices A-C and the v4 addendum);
  - `TRACE_AI_SENTINEL_ORGANIZED_MASTER_FUTURE_VISION.pdf` (42 pages);
  - the owner's supplementary brief.
  - Text was extracted with a standard-library script (`scratchpad/pdftext.py`; no poppler or PDF package
    installed).
- New, static roadmap content only (reads/writes no data):
  - `ui/future_vision/{__init__,model,render,content_anti_crime,content_safety,content_advanced,content_shared}.py`
  - `ui/pages/future_vision.py`
  - `tests/test_future_vision.py` (11 tests)
- `app.py`: one new sidebar group "Future Vision" with page "Future Vision — TRACE-AI SENTINEL" (backup
  `backup_future_vision_nav_20261202_150430`). No other route changed.
- Content:
  - 38 named innovations, each with id, hierarchy, status, purpose, environments, intelligence, a numbered workflow
    with at least one human-decision step, candidate technologies, benefit, safeguards and metrics:
    - ANTI-CRIME A1-A5;
    - SAFETY B1-B18 in 5 groups (B16 has 3 named sub-workflows: construction, forklift/machinery, exits/evacuation);
    - ADVANCED C1-C14 plus C15 INVESTIGATE case lifecycle (from the SENTINEL PDF; C7 has a ROXANNE-inspired
      sub-workflow).
  - Plus:
    - 9 shared foundations (7.1-7.9) with workflows;
    - the three graph layers;
    - the Appendix C integrated incident timeline;
    - a binding safeguards table;
    - the visual-vs-sensor research comparison (10 dimensions × vision/sensor/hybrid, a use-case-dependent
      conclusion, an 8-step research workflow);
    - capability ladder, model candidates, datasets, metrics, benchmark rules and hardware strategy;
    - 5 roadmap stages with gates, and the priority table.
  - Mobile Community Assist (B11), Neighbour-to-Neighbour Help Network (B12) and FOODBRIDGE (B13) are separate
    records with separate workflows, plus a comparison table.
  - Wildlife & Biological Hazard Intelligence is named exactly; "Mr. Shadow" is not used.
  - "Normal Monitoring" is shown only as Not finalized.
  - Remote mobile CCTV viewing is noted as already existing.
  - Each enhancement card states what exists today (from this ledger).
- Verification:
  - `tests.test_future_vision` 11 OK. It checks:
    - every required name, in its part;
    - the eleven-part structure and a human step;
    - foundations, stages and research present;
    - the three community-assistance concepts are separate, with the exact N2N workflow and FOODBRIDGE prohibitions;
    - corrections and status discipline (no SENTINEL item claims to exist);
    - HTML escaping;
    - registration, 7 tabs and 38 unique open buttons;
    - search filtering;
    - inline details;
    - the page reads/writes no data.
  - Browser (adapted Playwright skill, clone `fv1` on 127.0.0.1; `outputs/qa_screenshots/future_vision/`):
    - all 7 tabs desktop + mobile: 0 exceptions, 0 px overflow, 0 clipped elements;
    - dialogs NIN (8 steps), N2N (7), FOODBRIDGE (8, 3 human), B16 (23 incl. sub-workflows) and C7 (12) render with
      all sections and close with Escape;
    - search narrows to FOODBRIDGE;
    - the inline toggle renders all 18 Safety details;
    - keyboard: arrow keys move between tabs, Tab reaches a card, Enter opens its dialog with focus inside, Escape
      closes it; focus visible;
    - sidebar 24 links; FIND, PROTECT, Evidence upload, Forensic integrity and Evidence graph load without
      exceptions.
  - No live database, evidence or upload file changed (newest DB write is the 12-01 18:03 cleanup).
- **Correction to Phase 1 (12-01):**
  - `final20` ran on a clone made at 17:40, BEFORE the 18:03 live cleanup, so it did not exercise the cleaned data.
  - `final21` (12-02) showed 9 legacy failures/errors in `test_platform_expansion` / `test_trace_ai_2_0`. Their
    `isolate_real_database()` copies the live DBs and expects the demo case INV-2026-HQ-0941 and CAM-LIVE-01, which
    were removed. A 10th failure was the claims test (`test_m14b`) flagging "immutable" / "legal admissibility" in my
    new roadmap text.
  - Fixes:
    - (a) new fixture `tests/fixtures/legacy_live_snapshot/` (the integrity-checked pre-cleanup sqlite-backup
      snapshots, README included); `tests/helpers.py` copies it when present (backup
      `backup_legacy_fixture_20261202_152730`). Test expectations are unchanged. This is the "dedicated fixture
      directory" the Phase 1 brief asked for.
    - (b) roadmap wording changed to "preserved unmodified" / "tamper-evident audit" / "a legal and procedural matter
      software cannot guarantee".
  - **`final22`: Ran 694, 690 passed, 0 failed, 0 errors, 4 skipped (known fixture skips), 0 Python warnings.**
- Not done:
  - Phase 2 (3D animation) not started.
  - `find_v2` agent still paused at the usage limit (partial, unverified).

## 2026-12-02 - CSEV — CCTV Sovereign Evidence Vault (Future Vision flagship; coordinator)
- What it is: a FUTURE PROPOSAL / R&D flagship added to the Future Vision page. **No CSEV software exists**: no cloud,
  uploads, credentials, key management, camera connections or anti-deletion engine. No vendor selected; no real-world
  CCTV validation.
- Placement: TRACE-AI SENTINEL → ANTI-CRIME → CCTV Evidence Persistence & Anti-Deletion Intelligence → CSEV. It is a
  flagship section at the top of the Anti-Crime tab, before the existing A1-A5 cards (now under an "Anti-Crime
  innovations" sub-heading).
- Unchanged: the existing 38 innovation records and the 7 tabs. Additions elsewhere:
  - Roadmap Stage 3 lists CSEV;
  - the Overview hierarchy box reads "5 innovations + flagship CSEV".
- Files:
  - new `ui/future_vision/content_csev.py`, which holds:
    - the flagship record;
    - seven component records CSEV-01..07 in the eleven-part structure;
    - the 12-stage architecture;
    - the illustrative one-hour timeline (Camera 17, 4 hours × 60 minute-cells);
    - 10 upload statuses;
    - the encryption-vs-deletion table;
    - the 5-level owner-authority ladder and rules;
    - five scenarios A-E;
    - 15 technology candidates and 13 comparison criteria;
    - `storage_plan()` with explicit assumptions and rows for 1/10/50/100 cameras;
    - safeguards (incl. DPDP Act 2023 / IT Act 2000, subject to legal review);
    - integrations;
    - a four-way status-discipline table.
  - modified `ui/future_vision/render.py` (CSS for flagship/timeline/ladder plus 4 HTML helpers);
  - modified `ui/pages/future_vision.py` (`_csev()` section; `_card_grid` prefix parameter, CSEV cards keyed
    `fv_csev_open_`; search summary counts CSEV components; planning calculator with no assumed prices);
  - modified `ui/future_vision/content_shared.py` (Roadmap Stage 3 entry);
  - new `tests/test_csev_future_vision.py` (14 tests).
- Wording: the existing claims test (`test_m14b`) reserves "encrypted", "immutable" and "legal admissibility" for
  implemented guarantees, so CSEV text uses "encryption-protected", "under encryption", "Azure Blob Storage
  immutability policies" and "whether evidence is accepted in court". The `test_future_vision` no-network check
  flagged the word "requests" in a caption, so it was reworded. Both tests are unchanged.
- Illustrative planning numbers. Assumptions: 2.0 Mbps video + 64 kbps audio, 24 h/day, 30-day retention, 2 copies,
  2 % overhead, 25 % headroom; decimal units.
  - Per camera: 22.74 GB/day.
  - 100 cameras: 2 274 GB/day, 136.4 TB stored, 206 Mbps sustained / 263 Mbps provisioned.
  - No prices are assumed.
- Verification:
  - Targeted `tests.test_csev_future_vision` + `tests.test_future_vision` + `tests.test_m14b_review_scope_and_claims`:
    29 OK.
  - Browser (`<USER_HOME>/trace-ai-tools/qa/csev.mjs`, clone `cs1` on 127.0.0.1; screenshots
    `outputs/qa_screenshots/csev/`), desktop and mobile:
    - flagship, 4 timeline rows, 5 ladder levels;
    - 0 exceptions, 0 overflow, 0 clipped elements, 0 console errors;
    - all 7 component dialogs (desktop; 2 on mobile) open with workflows (6-8 steps) and close with Escape;
    - the 5 scenario expanders show their workflows (7/6/6/6/6 steps);
    - the calculator at 100 cameras gives 2,274 GB / 136.42 TB / 263.2 Mbps;
    - search "trimmed" → CSEV-05 and CSEV-06;
    - the other 6 tabs: 0 exceptions, 0 overflow;
    - keyboard: Tab reaches CSEV-01 (6 presses), focus visible, Enter opens, Escape closes.
  - **Full regression `final23`: Ran 708, 704 passed, 0 failed, 0 errors, 4 skipped (known), 0 Python warnings.**
  - No live database or upload file changed.
