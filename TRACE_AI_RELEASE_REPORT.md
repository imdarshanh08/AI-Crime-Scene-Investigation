# TRACE-AI release report and final acceptance assessment

Date: 2026-11-28, updated 2026-11-29 01:45 (pause). Branch `main`, HEAD `4a130c5`. **Nothing from this session is
committed** (D4/D5: commits need the owner's authorization). Every status below is backed by a
test, a measurement or a code check recorded in `TRACE_AI_DEVELOPMENT_LEDGER.md`. Nothing is
marked complete because a screen exists. This version supersedes the 22:48 and 23:55 reports.

## 1. Verdict

**Not ready for operational forensic use. Ready as a single-user, local demonstration build (the
scope set by decision D3), once the owner has reviewed and committed the working tree.** XSRF
protection is now on and verified in a browser (2026-11-29).

Why not operational:
1. There is no authentication or access control (by design for the demo: C1/C3), and the audit
   log is not tamper-evident.
2. FIND accuracy on CCTV footage has not been measured: there is no labelled ground truth.
3. Milestone 4 (open-vocabulary search, embeddings, re-identification in FIND) and speaker
   diarization (Milestone 8) need models that are not installed, plus benchmarks first.
4. PROTECT has run only in simulation (a 10-minute soak), never against physical RTSP cameras or
   for hours.

What changed since 22:48 (each with a test that fails on the old code, unless marked new):
- **Defects found and fixed:** the Settings page crashed for every selected investigation (a
  missing import, found by a whole-code static scan); the Evaluation page crashed on the real
  data (`KeyError: 'suite'`, found by the page-timing run, missed by every test); a job
  interrupted by a server stop blocked the same examination forever; the unified forensic
  report showed an invented "Authenticity score=100".
- **New:** saved Evidence Graph views; speech regions with a per-region language (installed
  models only); FIND, examination and processing jobs in one Settings view; an "Original files"
  view of everything held for one file; keyboard use of the 3D viewer; an "Over time" graph tab; what the camera saw during each speech
  region of the same CCTV file;
  a regression test that renders every page for every investigation on a copy of the real data.
- **Accessibility:** contrast, motion, colour-only status and missing text alternatives fixed
  after a static WCAG 2.1 AA review.
- **Measured:** server-side render time of every page; a 10-minute PROTECT soak; a real PyTorch
  out-of-memory error, plus the finding that this driver never raises one (it spills into
  system memory).

## 2. Milestones

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 0 | Project audit and pending-work register | COMPLETE AND VERIFIED | Ledger sections 1-3: baseline hashes, test baseline, register with 6 statuses |
| 1 | FIND background processing, cancellation, progress | COMPLETE AND VERIFIED | A late cancel no longer turns a finished search into FAILED; bounded job memory; job status survives a restart (INTERRUPTED), with a real child-process restart test |
| 2 | FIND streaming uploads | COMPLETE AND VERIFIED (one limit) | Chunked, hashed while written, atomic rename, size limit, never overwrites. Limit: Streamlit already holds an upload in memory, so no RAM is saved (measured, disclosed) |
| 3 | Shared GPU coordination | COMPLETE AND VERIFIED (one limit) | One long GPU job at a time, a time-limited wait, then CPU fallback; low-memory fallback; peak 2 → 1 concurrent GPU jobs. The CPU retry works with a real `torch.OutOfMemoryError`. Limit: this driver (621.40) spills oversized allocations into system memory instead of failing, so the free-memory threshold is the effective guard |
| 4 | Advanced FIND visual intelligence and re-ID | NOT IMPLEMENTED (BLOCKED, Q10) | Needs CLIP or open-vocabulary models, a vector index and labelled footage; 4 GB VRAM. OSNet re-ID exists outside FIND (rank-1 0.575 on Market-1501) |
| 5 | Unified Digital Forensics and gatekeeper | PARTIAL | Status from findings; PROTECT import; Hypothesis Lab and Document Forensics isolation, XSS, fixed confidences; invented authenticity score removed; interrupted jobs no longer block re-runs. Open: gatekeeper fallback to the HQ case (needs an "unassigned" decision) |
| 6 | Video, image and acoustic forensics | PARTIAL | Quarantine for rejected uploads; no invented acoustic confidences; ordinary words no longer read as document codes. The Media Authenticity page stays unreachable and its fixed confidences are in legacy code nothing calls (checked). Open: accuracy of image and audio screening indicators not measured |
| 7 | Audio intelligence (ROXANNE-inspired) | PARTIAL | Model provenance; word timings; investigator vocabulary (synthetic: 3/11 → 10/11 terms); transcript search; rule-based mentions; **speech regions (Silero VAD) and per-region language (Whisper)**, known-answer synthetic test. Open: an NER model, WER and VAD accuracy on real speech |
| 8 | Speaker analysis and conversation networks | PARTIAL / BLOCKED | Shared-mention pairs between recordings (leads only). Diarization not implemented (no model). Speaker identification, voiceprints and accent analysis BLOCKED (D8, Q2, Q3) |
| 9 | Evidence Graph and network analysis | PARTIAL | Closeness, link proposals (proposal only), isolated evidence, metric meanings; **saved views** (versioned, per case, never overwritten); review status shown by line style too; **"Over time"**: activity per recording and time bin, first and last sighting per tracked entity. Open: verification on a large real case |
| 10 | Audio-video bidirectional intelligence | PARTIAL | Existing cross-modal proposals; **new:** each speech region of a CCTV file's own audio track listed with that file's detections inside it (one clock, a co-occurrence, not who spoke). Open: speech and video from different devices (needs anchored clocks), measured accuracy |
| 11 | Hybrid Blender 3D reconstruction | PARTIAL | Legacy viewer script injection fixed; forensic viewer usable from the keyboard (chips, event list, canvas panning, evidence-frame `alt`); all viewer scripts pass `node --check`. Open: visual quality, comparison views, a browser test |
| 12 | PROTECT completion | PARTIAL | Acoustic alerts from measured impulses; alert import fixed; **10-minute simulation soak**: steady 29.5 frames/s, memory levels off (0.12 MB/min in the second half), no queue growth, recovery after an unreadable source. Physical RTSP and multi-hour runs NOT EXECUTED |
| 13 | Cross-module architecture | PARTIAL | Shared GPU coordinator and safe upload; restart recovery for FIND, examinations and processing jobs, with one status view; one read-only identity view per original file (X-EVID). Open: a shared identity key in every table (needs a migration), a shared job framework with cancellation |
| 14 | Security, performance, UI, database | PARTIAL | Fixed: XSS, review page cross-case exposure, unsupported claims, the Settings and Evaluation crashes; accessibility static review fixed; page render times measured (warm under 0.6 s for 19 of 23 pages; PROTECT 7.4 s cold). XSRF protection on, verified in a browser (upload accepted with the token, refused with 403 without it; case, upload and processing workflows work). Open: RTSP passwords in plain text (needs a migration), browser and screen-reader accessibility test |
| 15 | Regression, integration, end-to-end testing | IMPLEMENTED, NOT FULLY VERIFIED | Full suite after every batch (13 full runs this session, one stopped by the session ending; the last with XSRF on); every new test checked against the old code; a night-time-only failure fixed; the gap shown by DEF-EVAL-01 closed by a test that renders every page for every investigation on a copy of the real data. No browser end-to-end run |
| 16 | Documentation and release | COMPLETE for this release | Ledger, architecture, ROXANNE comparison, test, benchmark, security, user, installation and this release report. Not reviewed by a second person |

## 3. Verification evidence

- **Defects:** each fix has a test that fails on the backed-up old code and passes on the new
  code; new functions have positive tests with known answers.
- **Real data:** checked read-only at the start (15:59), at 22:16, 22:47 and 23:30 (section 6).
- **Test isolation:** every full run uses a copy with rewritten paths and 0 references to the real
  project; tests use temporary databases and folders. Measurements (page timing, soak) ran in a
  separate copy or with temporary databases.

## 4. Test counts

**Final full run (2026-11-29 01:31:26-01:43:02, isolated clone `final12`, every change included, XSRF on):**

| Tests | Passed | Failed | Errors | Skipped |
|---|---|---|---|---|
| **412** | **408** | **0** | **0** | **4** |

The 4 skips are tests whose video files are not in the repository ("Mixkit test video not found
on disk" x2, "Required test videos not found on disk" x2). 115 tests were added this session.
Full-run history: 343 → 355 → 357 (1 night-only error, fixed) → 372 → 384 → 391 → 398 → 399 →
407 → 410 → 412 → 412 (XSRF on), all others passing. Details: `TRACE_AI_TEST_REPORT.md`.

## 5. Benchmarks and measurements (measured only)

| Area | Result | Data and limit |
|---|---|---|
| Object detection (YOLOv8n) | mAP50 0.608; person AP50 0.770 | coco128, 2026-11-18. Not CCTV |
| Throughput | 69.4 frames/s, peak RAM 1413 MB | 4 case recordings, 3008 frames, GPU |
| Long recording | 5 min 720p in 126.6 s, peak RAM 945 MB | 10-60 min not measured |
| Tamper detection | 0/10 false alarms; 60% of edits detected; hidden deletions 0/5 | Controlled edits of case videos |
| Re-identification (OSNet) | rank-1 0.575, mAP 0.309 | Market-1501; people only |
| Glass-break sound (PANNs) | AP 0.971; precision 1.00, recall 0.775 at 0.30 | ESC-50 subset; gunshots not measured |
| Speech vocabulary | 3/11 → 10/11 terms, 0/11 false insertions | Synthetic speech, tiny model |
| Speech regions | 2 of 2 sentences found, starts within 0.5 s; 0 regions in near-silence | Synthetic speech; real recordings not measured |
| 3D compile (Blender) | 4.5-14.1 s per scene | Stored runs |
| Page render (server side) | App start 5.74 s; warm under 0.6 s for 19 of 23 pages; PROTECT 7.41 s cold / 1.25 s warm; Incident reconstruction 2.29 / 1.05 s | Copy of the real data, case with 3 sources and 13 observations; browser time not included |
| PROTECT soak (simulation) | 600 s, 17 610 frames, 29.4 → 29.6 frames/s, RSS 1351 → about 1400 MB then flat, 0 dropped | Synthetic stream, temporary databases; no RTSP |
| GPU memory | A request for twice the VRAM succeeded (spilled into system memory) | RTX 3050 4 GB, driver 621.40 |

Scenario-evaluation labels in the database were entered by a script, not by a person, so they are
not used as ground truth. Details: `TRACE_AI_BENCHMARK_REPORT.md`.

## 6. Database and evidence preservation

Latest read-only check: 2026-11-29 01:43, after every code change of the session, against the
session-start baseline (2026-11-28 15:59):

| Check | Result |
|---|---|
| Integrity, all four databases | `integrity_check` ok, 0 foreign-key violations, empty WAL files |
| File hash, schema, per-table row hashes | Identical to the baseline for all four databases |
| Master database | Schema 19, SHA-256 `3acd460adba8b7aface7881eb3380bb902c90f44aa282ef05cb555e315168a1e` (unchanged), 5 investigations, 11 sources, 30 observations |
| Historical audit entry `log_id` 1975 | Unchanged; still the highest entry (nothing wrote to the real database) |
| Protected folders (database, uploads, outputs, backups) | 1754 → 2075 files: 321 added, all inside this session's backup folders (code backups and two tools copies); 0 removed; 0 modified |
| Backup manifests | 32 folders with manifests: all files present and matching |
| `sandbox/` | Unchanged (175 files); deletion awaits a decision (Q9) |
| Runtime folders | `outputs/find_jobs`, `outputs/quarantine`, `outputs/graph_workspaces` do not exist: no test or measurement touched the real outputs |

Earlier checks at 22:16, 22:47, 23:30, 00:36 and 00:56 gave the same result. Measurements used scratch copies
or temporary databases only.

## 7. Backups and changed files

**Timestamped backups made this session** (project root, git-ignored, each with `MANIFEST.sha256`):
`backup_m1m2_20261128_160330`, `backup_m3_gpu_20261128_161520`, `backup_m5_20261128_163719`,
`backup_m5b_20261128_165041`, `backup_m7_audio_20261128_165255`, `backup_m6_quarantine_20261128_171113`,
`backup_m12_acoustic_20261128_171514`, `backup_m9_graph_20261128_171747`,
`backup_m14_viewer_20261128_172348`, `backup_m16_docs_20261128_172750`,
`backup_m14b_claims_review_20261128_222401`, `backup_m15_find_records_20261128_223008`,
`backup_m15b_clock_20261128_223312`, `backup_m8_mentions_20261128_223518`,
`backup_m8b_codes_20261128_223626`, `backup_m9b_workspaces_20261128_225740`,
`backup_m14c_a11y_20261128_230302`, `backup_m14d_settings_20261128_230434`,
`backup_m6b_authscore_20261128_230806`, `backup_m13_jobs_20261128_231044`,
`backup_m7b_vad_20261128_232527`, `backup_m15c_eval_20261128_232758`,
`backup_m11_keyboard_20261129_000127`, `backup_m13b_identity_20261129_001512`,
`backup_m9c_temporal_20261129_004138`, `backup_m10_avsync_20261129_005731`, `backup_sec_xsrf_20261129_012253`. No existing backup was
changed.
`backup_session_tools_*` folders hold copies of the verification scripts, the baseline fingerprint
(`m0/baseline.json`) and the logs, because their originals are in a temporary scratch folder.

**New files (37):** services `gpu_coordinator.py`, `media/safe_upload.py`,
`audio/transcript_mentions.py`, `audio/speech_regions.py`, `evidence_graph/workspaces.py`; 23 test
files `tests/test_m*.py`; 9 documents (`TRACE_AI_*.md`). The app also creates
`outputs/quarantine/`, `outputs/find_jobs/` and `outputs/graph_workspaces/` when used; none exists
yet in the real project.

**Changed files (49):**
- Services (17): `find/finder_engine.py`, `media/media_processor.py`, `media/intake.py`,
  `protect/protect_engine.py`, `protect/threat_engine.py`, `detection/yolo_detector.py`,
  `reconstruction/trajectory.py`, `forensics/document_forensics.py`, `forensics/hypothesis_lab.py`,
  `forensics/unified_orchestrator.py`, `forensics/authenticity.py`, `audio/acoustic_forensics.py`,
  `audio/whisper_transcriber.py`, `evidence_graph/analysis.py`, `evidence_graph/visualization.py`,
  `gatekeeper/gatekeeper.py`, `evaluation/results.py`.
- UI (27): `app.py`, `ui/theme.py`, `ui/case_scope.py`, `ui/components_3d/detroit_viewer.py`,
  `ui/components_3d/forensic_viewer.py`,
  `ui/components_graph/cytoscape_viewer.py`, `ui/pages/` `find_workspace`, `settings`,
  `protect_workspace`, `audio_analysis`, `evidence_graph`, `document_forensics`, `hypothesis_lab`,
  `review`, `dashboard`, `forensic_integrity`, `enhancement_studio`, `landing`, `evidence_upload`,
  `image_evidence`, `incident_reconstruction`, `repository`, `evaluation`; `ui/views/`
  `event_review_view`, `sighting_comparison_view`, `workstation_view`, `association_view`.
- Tests (3): `test_phase3c2_scoping`, `test_trace_ai_2_0`, `test_platform_expansion`.
- Docs (1): `README.md`.
- Config (1): `.streamlit/config.toml` (`enableXsrfProtection = true`).

Git status (01:43): 97 entries at session start, 153 now. The 56 new entries are exactly the 37 new
files and the 19 changed files that were clean before the session; the other 30 changed files
were already modified before it. No entry disappeared.

## 8. Install and run

See `TRACE_AI_INSTALLATION_GUIDE.md`. In short: Python 3.11 virtual environment, PyTorch 2.11 from
the CUDA 12.6 index, `pip install -r requirements.txt`, then
`.\.venv\Scripts\streamlit.exe run app.py`. Back up `database/` and `outputs/` before upgrading.
Usage: `TRACE_AI_USER_GUIDE.md`.

## 9. Blockers and decisions needed

| Item | What is needed | Risk if done carelessly | Safe alternative |
|---|---|---|---|
| XSRF (Q11) | **Done 2026-11-29** (owner-approved): verified in an isolated browser check and enabled; both temporary processes stopped | — | — |
| Commits (Q8) | Owner reviews the working tree and authorizes commits | Unreviewed code in history | Leave uncommitted; backups exist |
| Heavy models (Q10) | Approve installs (open-vocabulary detector or CLIP, FAISS, pyannote, spaCy/transformers) and benchmarks first | VRAM exhaustion on 4 GB; unmeasured accuracy | Keep current models; rule-based mentions |
| Face matching, speaker ID, accent, authorship (Q1-Q4) | A policy decision; currently prohibited (D8) | Identifying people | Stay prohibited |
| Gatekeeper fallback to the HQ case | Decide on an "unassigned" case | Evidence filed under the wrong case | Refuse uploads without a case (pages already do) |
| RTSP password encryption | Key-management decision and a data migration | Irreversible change to camera records | View-only camera accounts |
| Nullable document confidence (Q12) | Approve a schema migration | Irreversible migration | Keep 0.0 with `confidence_status` NOT_APPLICABLE (current) |
| 3D classification labels (Q5), gatekeeper state names (Q6) | Decisions | Contradicting D7/C4 | Keep the current model |
| `sandbox/` deletion (Q9) | Approval | Losing files | Leave it (verified unchanged) |
| Physical RTSP cameras | Hardware on the network | — | Simulation soak (done) |

## 10. Release-readiness assessment

| Criterion | Met? |
|---|---|
| Full regression suite passes on an isolated copy | Yes: 408 passed, 0 failed, 0 errors, 4 skipped |
| Every fix has a test that fails on the old code | Yes; new functions have known-answer tests |
| Real evidence and databases unchanged; backups intact | Yes (section 6) |
| No fabricated results, confidences or forensic conclusions | Yes for every path reviewed; invented confidences and the authenticity score removed |
| D8 prohibitions respected | Yes: no face recognition, person or speaker identification, or guilt labelling |
| Investigation isolation | Yes for every page reviewed |
| Every page renders with real case data | Yes: all 24 page visits for each of the 5 real investigations and with none selected (144 renders) give 0 errors on a copy of the real data; now a regression test (`test_m15d`) |
| Security baseline for a local demo | Partly: XSRF on and verified; RTSP passwords still in plain text |
| Accessibility | Partly: static WCAG review fixed; no browser or screen-reader test |
| Accuracy measured on CCTV | No |
| Browser end-to-end run | Partly: FIND upload, case creation and selection, CCTV upload and examination, with XSRF on |
| Committed and reviewed | No (needs authorization) |

**Assessment:** suitable for the single-user demonstration it was designed for, with its
limitations stated on screen and in these documents. It should not be used for real
investigations until access control exists, RTSP passwords are encrypted and FIND accuracy has
been measured on labelled footage.
