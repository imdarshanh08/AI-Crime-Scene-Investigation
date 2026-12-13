# TRACE-AI Parallel Intelligence Upgrade — Final Acceptance Audit

**Date:** `2026-12-10`  
**Workstreams Executed in Parallel:**
- **Workstream A (FIND):** NLP-Powered Home Object Retrieval (`services/find/*`, `ui/pages/find_workspace.py`)
- **Workstream B (INVESTIGATE):** Digital Forensics → Evidence Check Enhancement (`services/upload_integrity/*`, `ui/pages/evidence_upload.py`, `services/reports/report_generator.py`)
- **Workstream C (PROTECT):** Manual + NLP-Powered Alert Configuration (`services/protect/*`, `ui/views/protect/configure.py`)
**Backups Created Before Edits:**
- `backup_parallel_upgrade_20261210_143325/MANIFEST.sha256` (Coordinator pre-edit snapshot)
- `backup_find_nlp_20261210_143623/MANIFEST.sha256` (Workstream A)
- `backup_workstream_b_20261210_143524/MANIFEST.sha256` (Workstream B)
- `backups/backup_workstream_c_20261210_143750/MANIFEST.sha256` (Workstream C)

---

## 1. Original Architecture Inspected

Before implementing changes, the existing `D:\CrimeInvestigationAI` codebase, tests, and schemas were audited across all three subsystems:

- **FIND (`services/find/finder_engine.py`, `motion_gate.py`, `track_continuity.py`, `find_import.py`, `ui/pages/find_workspace.py`):**
  - 4-step Streamlit `HOME`-only workflow (`SHOP` disabled by design). Uses `yolo11s.pt` (`1280 px` GPU via `services/gpu_coordinator.py`, `640 px` CPU fallback) limited to 80 COCO classes, HSV color-histogram reference matching (`cv2.HISTCMP_CORREL`), and `KI-21` refusal (`CANDIDATE_UNSUPPORTED_CLASS`) for unknown nouns/modifiers. Previously had no structured attribute/spatial NLP parser, no visual attribute verification, no detection cache, and mixed spatial anchor nouns into `target_classes`.
- **INVESTIGATE — Evidence Check (`services/upload_integrity/*`, `ui/pages/evidence_upload.py`, `services/forensics/*`, `services/reports/report_generator.py`):**
  - Options A (`digital_forensics_workflow.py`), B (`standard_export_check.py`), and C (`advanced_source_integrity.py` Modes 1/2/3) live in `ui/pages/evidence_upload.py`, backed by write-once JSON + hash-chained `.reviews.jsonl` records in `OUTPUT_DIR/upload_examinations/<case>/<source>/` and Gatekeeper SHA-256 verification. Previously lacked a unified 11-characteristic export schema, standardized 4-state comparison statuses (`MATCH` / `DEVIATION` / `NOT VERIFIABLE` / `INCONCLUSIVE`), illustrative Mode 2 presets/selectors, FPS-resampling awareness in Mode 3, full stream/timestamp deltas in Mode 3, and explicit 4-part epistemic breakdowns.
- **PROTECT (`services/protect/protect_engine.py`, `threat_engine.py`, `live_monitor.py`, `weapon_detector.py`, `ui/views/protect/configure.py`):**
  - 4-area Command Centre (`MONITOR`, `CONFIGURE`, `ALERTS & RESPONSE`, `INTELLIGENCE`) supporting `RECORDED` simulation replay (`SIMULATION_SANDBOX`) and `LIVE` RTSP sweeps across 7 active rule types (`ZONE_INTRUSION`, `SCHEDULE_ENTRY`, `CROWD_SURGE`, `CAMERA_TAMPERING`, `CONFRONTATION`, `WEAPON_LIKE`, `ABANDONED_OBJECT`). Previously lacked natural-language rule parsing, a unified manual+NLP rule contract with mandatory operator approval, zone/class enforcement on `SCHEDULE_ENTRY`, and had a daytime wrap bug `(hour >= start_h) or (hour < end_h)` in `process_protect_stream_sample`.

---

## 2. Files Created

| File | Workstream | Lines | Bytes | Purpose |
|---|---|---:|---:|---|
| `services/find/nlp_query_parser.py` | A (FIND) | 700 | 30,303 | Pure-Python NL parser for target, category, colors, shapes, sizes, materials, features, spatial relations, negations, and uncertainty; preserves `KI-21`. |
| `services/find/visual_reranker.py` | A (FIND) | 774 | 31,952 | HSV + CIELAB color scorer, relative size & shape/detail scorer, spatial-anchor geometry scorer, anchor/color region proposals, post-scan OSNet batch similarity, and pluggable OpenCLIP interface (`open_clip_available()`). |
| `services/find/embedding_cache.py` | A (FIND) | 126 | 4,443 | Dynamic `<OUTPUT_DIR>/find_cache` two-tier memory + disk detection cache keyed by file SHA-256/fingerprint and detector settings. |
| `tests/test_find_nlp_upgrade.py` | A (FIND) | 565 | 26,516 | 10 unit/integration/benchmark tests for FIND NLP upgrade. |
| `services/upload_integrity/export_characteristics.py` | B (INVESTIGATE) | 1,259 | 66,632 | Canonical 11 CCTV export characteristics, 4-state evaluator (`MATCH`, `DEVIATION`, `NOT VERIFIABLE`, `INCONCLUSIVE`), illustrative self-selected presets, and 4-part epistemic breakdown builder. |
| `tests/test_evidence_check_upgrade.py` | B (INVESTIGATE) | 504 | 25,635 | 8 tests covering Mode 1, Mode 2 presets/selective/masked-tampering/no-audio/`INCONCLUSIVE`, Mode 3 FPS resampling & cuts, PDF rendering, validation, and UI gating. |
| `services/protect/nlp_rule_parser.py` | C (PROTECT) | 962 | 39,507 | Pure-Python offline NL instruction parser mapping monitoring intents to the shared `StructuredProtectRule` schema and rejecting unsupported/ambiguous/invalid inputs. |
| `tests/test_protect_nlp_rules.py` | C (PROTECT) | 658 | 28,585 | 11 tests covering Manual+NLP convergence, prompt examples, unsupported/invalid rejections, mandatory approval gate, schedule/zone execution, and alert persistence. |

---

## 3. Files Modified

| File | Owner | Lines | Bytes | Key Changes |
|---|---|---:|---:|---|
| `services/find/finder_engine.py` | Workstream A + Coordinator | 2,530 | 119,336 | Integrated `nlp_query_parser`, `visual_reranker`, `embedding_cache`, `allow_open_vocab`, dynamic `<crops_dir>/<search_id>_nlp_meta.json`, post-scan OSNet via `gpu_coordinator`, and CUDA OOM / `INTERRUPTED` propagation fix. |
| `ui/pages/find_workspace.py` | Workstream A + Coordinator | 1,166 | 68,017 | Added `_render_nlp_parse_card`, `open_vocab_{env}` opt-in toggle, Step 4 ranked candidate/attribute/spatial view, separated `EXACT_CLASS` vs `VISUAL_CANDIDATE` banner, and `_html.escape()` across HTML renders. |
| `services/upload_integrity/__init__.py` | Workstream B | 89 | 2,762 | Re-exported 11-characteristic & epistemic symbols cleanly. |
| `services/upload_integrity/standard_export_check.py` | Workstream B + Coordinator | 705 | 35,316 | Extended `extract_export_profile` (registered in `_PROFILE_OUTPUT_KEYS`), selective 11-characteristic output, fail-closed `case_id`, and post-analysis SHA-256 verification. |
| `services/upload_integrity/advanced_source_integrity.py` | Workstream B + Coordinator | 1,291 | 61,159 | Enhanced Mode 1 (11 characteristics), Mode 2 (`selected_characteristics` / `preset_id` + `_run_submitted_only` anti-masking), Mode 3 (11-char comparison, stream/timestamp deltas, FPS-resampling alignment), fail-closed `case_id`, and post-analysis SHA-256 check. |
| `services/upload_integrity/review.py` | Workstream B | 396 | 20,958 | Extended `summarise_record()` additively with `sha256`, `characteristics_rows`, `characteristics_summary`, `epistemic_breakdown`, and `limitations`. |
| `ui/pages/evidence_upload.py` | Workstream B | 1,125 | 66,857 | Added Mode 2 `"CCTV Export Characteristics Selection"` UI (illustrative preset dropdown + 11 unselected checkboxes), Option B selective picker, Mode 1/2/3 4-state table, and 4-part epistemic display while preserving existing widget keys and disabled-button guard. |
| `services/reports/report_generator.py` | Coordinator | 872 | 44,757 | Rendered Source SHA-256, 11-characteristic status summary & comparison table, epistemic summary rows, and limitations in Evidence Check PDF sections with `esc()`. |
| `services/protect/protect_engine.py` | Workstream C + Coordinator | 2,039 | 93,007 | Added `list_configured_zones`, `list_supported_monitoring_capabilities`, `build_structured_rule`, `validate_structured_rule`, `activate_structured_rule` (`operator_approved=True` gate), fixed `SCHEDULE_ENTRY` daytime wrap via `check_after_hours` + optional `zone_coords`, and added `release_cached_memory()` in `extract_simulation_frame`. |
| `services/protect/threat_engine.py` | Workstream C + Coordinator | 785 | 32,959 | Mirrored optional `zone_coords` / `dwell_sec` enforcement on `SCHEDULE_ENTRY` and changed `_assemble_incident_record` `CONFIRMED_CROSS_CAMERA_TRANSIT` -> `POSSIBLE_TEMPORAL_ASSOCIATION` (`C7`). |
| `ui/views/protect/configure.py` | Workstream C | 502 | 27,605 | Added `"What would you like to monitor?"` unified manual + Method 2 Natural-Language Rule Assistant with parse preview, mandatory confirmation checkbox & button, `rule_sched_use_zone` checkbox (default `False`), and rule enable/disable toggle while preserving manual form keys. |

---

## 4. Database Changes and Migrations

- **SQLite Schema Version:** **Unchanged** (no migration added to `storage/db_manager.py`).
- **Live Databases Preserved Byte-for-Byte (Verified Pre & Post All Runs):**
  - `database/investigation_master.db`: SHA-256 `64750DE2F9027438BADB60FDDE179FEFA883938C98C365960015C84FF1E38723`, `PRAGMA integrity_check = [('ok',)]`, `schema_version = (19,)`.
  - `database/find_home.db`, `database/find_shop.db`, `database/protect_live.db`: SHA-256 `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` (`0` bytes).
- **Rich Metadata Storage Without Destructive Risk:**
  - **FIND:** `<OUTPUT_DIR>/find_crops/<search_id>_nlp_meta.json` and `<OUTPUT_DIR>/find_cache/<key>.json` (resolved dynamically per execution context).
  - **INVESTIGATE:** Write-once `OUTPUT_DIR/upload_examinations/<case_id>/<source_id>/*.json` + `.reviews.jsonl` + `reference_profiles/`.
  - **PROTECT:** Existing `protect_rules.parameters_json` (manual rules remain clean exact parameter dicts; NLP-approved rules store `_rule_meta`).

---

## 5. Dependencies Introduced

- **Zero new Python packages installed (`pip list` unchanged)** and **zero external model downloads performed**.
- Reused strictly local, pre-installed dependencies in `.venv` (`Python 3.11.9`, `torch 2.11.0+cu126`, `ultralytics 8.4.203`, `opencv-python 5.0.0.93`, `av 18.1.0`, `networkx 3.6.1`, `reportlab 5.1.0`, `streamlit 1.67.0`) and local weights (`models/yolo11s.pt`, `models/osnet_x1_0_msmt17.pth`).

---

## 6. FIND Implementation Details

- **NL Query Parsing (`services/find/nlp_query_parser.py`):** Splits spatial anchor prepositions (`on`, `above`, `near`, `next to`, `beside`, `under`, `below`, `inside`, `in front of`, `behind`) *before* extracting target object classes so `"Find a blue water bottle placed on the dining table"` extracts target `bottle`, color `blue`, and spatial relation `on -> dining table` instead of mixing `dining table` into `target_classes`. Supports color, size, shape, material/texture, distinguishing features (`with a zip`, `with a button`, `thin golden frame`), location clues, negations (`not red`), and explicit confidence/uncertainty notes.
- **Visual Intelligence & Reranking (`services/find/visual_reranker.py` & `finder_engine.py`):**
  - Runs `YOLO11s` once on sampled frames to collect target COCO classes + spatial anchor classes + (in opt-in `allow_open_vocab=True`) co-occurring container/electronics hints and HSV/CIELAB/edge contour proposals near spatial anchors or matching color/size constraints.
  - Verifies center-weighted HSV + CIELAB color purity, bbox-to-frame area ratio (`small`/`medium`/`large`), shape compactness/edge density, and geometric spatial relations against same-frame anchor boxes.
  - Optionally runs post-scan `OSNet-x1.0` (`models/osnet_x1_0_msmt17.pth`) reference-crop similarity blended with HSV histograms strictly after `del model` and `gpu_coordinator.release_cached_memory()`.
  - Caches per-frame detections cleanly in `<OUTPUT_DIR>/find_cache` (`embedding_cache.py`).
- **UI & Honesty (`ui/pages/find_workspace.py`):** Preserves 4-step `HOME` flow and `KI-21` refusal for bare/modifier/unsafe queries; renders parsed NL attributes pre-search; separates `EXACT_CLASS` (green) from `VISUAL_CANDIDATE` (cyan: estimated leads, not exact class) and `PROXY_CLASS` (amber).

---

## 7. INVESTIGATE Implementation Details

- **11 Canonical Export Characteristics (`services/upload_integrity/export_characteristics.py`):**
  1. Container format (`container_format`)
  2. Video codec (`video_codec`)
  3. Resolution (`resolution`)
  4. Frame rate (`frame_rate` — nominal fps + CFR/VFR mode)
  5. Bitrate (`bitrate`)
  6. GOP / keyframe interval (`gop_keyframe_interval`)
  7. Timestamp format / convention (`timestamp_convention`)
  8. Metadata expectations (`metadata_expectations` — `encoder_tag`, `reported_creation_time`, streams)
  9. Audio codec (`audio_codec`)
  10. Audio properties (`audio_properties` — stream presence, sample rate, channels, bitrate)
  11. A/V synchronization expectations (`av_sync` — start offset & duration diff)
- **4-State Vocabulary:** Every row outputs `status` in `("MATCH", "DEVIATION", "NOT VERIFIABLE", "INCONCLUSIVE")`, distinguishing unmeasured/absent metadata or absent audio in both files (`NOT VERIFIABLE`) and insufficient/unstable evidence (`<10` packets or severe VFR -> `INCONCLUSIVE`) from verified mismatches (`DEVIATION`, explicitly described as export/transcoding indicators rather than proof of tampering).
- **Three Enhanced Modes (`advanced_source_integrity.py` & `ui/pages/evidence_upload.py`):**
  - **Mode 1 (`submitted_only`):** Extracts all 11 standalone characteristics, packet/PTS/GOP/A-V metrics, and internal structural tests without assuming universal standards.
  - **Mode 2 (`reference_profile_comparison` — CCTV Export Characteristics Selection):** Accepts JSON profile OR selective 11-characteristic checkboxes OR illustrative self-selected presets (explicitly warned *"NOT a universal CCTV standard"*, with Mode 2 Run button remaining `disabled=True` until investigator explicitly provides input), always paired with `_run_submitted_only` so matching container headers cannot mask internal tampering.
  - **Mode 3 (`original_recording_comparison`):** Requires Gatekeeper-verified second registered source in the same case; compares all 11 characteristics, duration/FPS/PTS/A-V sync deltas, and frame alignment (using relative-PTS alignment when `orig_fps != sub_fps` with `FPS_RESAMPLED_COMPARISON` info caveat).
- **PDF & Epistemic Separation (`review.py` & `report_generator.py`):** Renders Source SHA-256, 11-characteristic counts & table, and separate **Observed Technical Facts**, **Detected Anomalies**, **Interpretations**, and **Cannot Be Established** rows with XML `esc()`.

---

## 8. PROTECT Implementation Details

- **Unified Rule Architecture (`services/protect/nlp_rule_parser.py` & `protect_engine.py`):**
  - Method 1 (Manual Configuration) and Method 2 (Natural-Language Configuration) converge onto the exact same `StructuredProtectRule` contract (`build_structured_rule` -> `validate_structured_rule` -> `activate_structured_rule`).
  - Dynamic introspection (`list_configured_zones`, `list_supported_monitoring_capabilities`) populates manual controls and NLP validation strictly from real cameras, configured zones, and the 7 implemented rule types (`RULE_TYPE_HELP`).
  - NLP rejects unsupported events (`OBJECT_REMOVED`, `FACE_RECOGNITION` / `D8`, `LICENSE_PLATE_OCR`, `ACOUSTIC_LIVE_RULE`, `VELOCITY_SPEEDING`, `LINE_CROSS`), out-of-range/empty schedules (`start_hour == end_hour`, `25:00`), missing/unknown/ambiguous zones, and missing parameters, with clear limitation text.
  - `activate_structured_rule()` refuses saving unless `operator_approved=True` — NLP rules can **never** auto-activate.
- **Engine Fix (`protect_engine.py`, `threat_engine.py`):** Fixed `SCHEDULE_ENTRY` daytime schedule evaluation to use `check_after_hours(hour, start_h, end_h)` cleanly and enforce optional `zone_coords` polygons when configured; fixed `C7` correlation label from `CONFIRMED_CROSS_CAMERA_TRANSIT` to `POSSIBLE_TEMPORAL_ASSOCIATION`.

---

## 9. Models & Technologies Selected, With Rationale

| Candidate Investigated | Decision | Hardware / Licence / Accuracy Rationale |
|---|---|---|
| **YOLO11s (`models/yolo11s.pt`) + Deterministic Attribute/Spatial Reranker** | **Selected (Active Core)** | Already installed (`ultralytics 8.4.203`, AGPL-3.0). Measured `231.3 MB` peak VRAM on RTX 3050 (`4 GB` budget) in real-footage test; TRACE-AI `find_v2` previously measured `YOLOv8n` COCO mAP `0.621` vs zero-shot CLIP ViT-B/32 mAP `0.476`. |
| **OSNet-x1.0 (`models/osnet_x1_0_msmt17.pth`) + HSV/Lab Histogram** | **Selected (Post-Scan Reference Reranker)** | Already local (`torch`, `services/correlation/osnet.py`). TRACE-AI `find_v2` measured Rank-1 `0.570` (`547.9 MB` VRAM) vs CLIP `0.094` and HSV `0.024` on Market-1501. Serialized after YOLO release via `gpu_coordinator`. |
| **Pure-Python Regex/Lexicon NLP (`nlp_query_parser.py`, `nlp_rule_parser.py`)** | **Selected (FIND & PROTECT NLP)** | `0 MB` VRAM, `< 1 ms` CPU latency, 100% deterministic, zero external API/privacy risk, no pip install needed (contrast: `GLiNER`/`spaCy` not installed). |
| **In-Process Numpy Cache (`embedding_cache.py`) vs FAISS** | **Selected (Numpy Cache)** | Avoids extra package install; `TRACE_AI_MODEL_EVALUATION.md` notes FAISS unnecessary below ~100k vectors. Delivered `16.86 s -> 1.20 s` repeat speedup on `HOME_CASE_002`. |
| **OpenCLIP ViT-B/32 / SigLIP ViT-B/16** | **Pluggable Adapter Only (Not Installed in `.venv`)** | Not installed in `.venv` (`open_clip_torch` / `transformers` require explicit install approval). Pluggable `OpenVocabScorer` interface implemented in `visual_reranker.py` returning `open_clip_available() == False` without hidden downloads. |
| **Grounding DINO / Florence-2 / SAM 2 / YOLO-World** | **Not Integrated** | Heavy downloads/dependencies not installed in `.venv`; per-frame video throughput poor on 4 GB RTX 3050 (`TRACE_AI_MODEL_EVALUATION.md` Section 8.2). |
| **PyAV 18.1.0 + OpenCV 5.0 (`probe.py` / `export_characteristics.py`)** | **Selected (Evidence Check)** | Already installed; single-pass packet/PTS/DTS/codec/GOP/audio introspection without external `ffprobe` binary dependency. |

---

## 10. Hardware and Performance Observations

Measured on `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)` + `15.32 GiB RAM` (`benchmark_parallel_upgrade.py` in isolated `%TEMP%`, real assets from `demo_evidence_library/`):
- **FIND (`HOME_CASE_002` `UMontreal_chute23_cam2.avi`, stride `60`):**
  - Cold NLP search (`"Find a dark handbag carried near the chair"` + reference photo): **`16.86 s`**, **`231.3 MB` peak CUDA VRAM**, `14` candidate appearances (`cache_hit = False`).
  - Warm repeat search (`"Find a dark suitcase near the chair"`, same footage/stride): **`1.20 s`** (**14x speedup**), `12` candidate appearances (`cache_hit = True`, YOLO skipped cleanly).
- **FIND (`HOME_CASE_001` `MSHome1_01_16-View1-Part1.mp4`, stride `30`):**
  - Open-vocab anchor-spatial search (`"Find the charger I left near the television"`, `allow_open_vocab=True`): **`3.59 s`**, `45` `VISUAL_CANDIDATE` regions near `tv` (honestly labelled non-exact).
- **INVESTIGATE (`CRIME_CASE_002` `CAM_FrontLeft.mp4` vs `FrontLeft_TAMPER_cut_demo.mp4`):**
  - Mode 1 (`NO SIGNIFICANT ANOMALY DETECTED`, `11/11 NOT VERIFIABLE`, `hash_preserved=True`), Mode 2 selective 4 chars (`4/4 MATCH`), Mode 3 (`HIGH FORENSIC CONCERN`, `6 MATCH`, `3 DEVIATION`, `2 NOT VERIFIABLE`, `574` missing unique original frames, `hash_preserved=True`), Option B selective 6 chars (`POTENTIAL INCONSISTENCY DETECTED`, `5 MATCH`, `1 NOT VERIFIABLE`).
- **PROTECT (`PROTECT_CASE_001` `MEVA G423`):**
  - NLP parse `"Alert me whenever a vehicle or person enters the parking area"` -> approved & saved `RULE-NLP-MEVA-01` (`ZONE_INTRUSION`) -> `process_protect_stream_sample(..., max_frames_to_sample=30)` completed in **`11.38 s`**, `6` frames sampled, **`3` `[SIMULATION]` alerts** stored in isolated `protect_alerts`. Process RSS at end of benchmark: **`2,138.6 MB`**.

---

## 11. Tests Executed

All commands below were executed against isolated `%TEMP%` databases/outputs after final code edits:

1. **Syntax Compilation (Sandboxed):**
   `.\.venv\Scripts\python.exe -B -X utf8 -m py_compile` across all 19 created and modified `.py` files.
2. **Backend Upgrade & Regression Suite (Sandboxed):**
   `.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_find_nlp_upgrade tests.test_evidence_check_upgrade tests.test_protect_nlp_rules tests.test_phase3a_find_reliability tests.test_fnd_query_normalisation.QueryNormalisationTests tests.test_find_benchmark tests.test_find_benchmark_v2 <UploadIntegrityTests non-AppTest methods> <OptionA/B/C/CustodyFixes> tests.test_evidence_check_review_pdf_20261205.EvidenceCheckReviewTests tests.test_phase3c1_protect tests.test_m12_protect_acoustic tests.test_pro_import_custody tests.test_prt_start_guard tests.test_p2_1_protect_simulation_model tests.test_forensics_core tests.test_storage tests.test_evidence_graph tests.test_p2_2_2_async_worker_db_isolation tests.test_phase0_isolation tests.test_phase1_database_reliability tests.test_pro_rtsp_robustness.{Masking,Connection,Disconnection}Tests -v`
3. **Streamlit `AppTest` UI Suites (Unsandboxed via `BypassSandbox: true`, strictly `%TEMP%` DBs, because Windows sandbox blocks Streamlit `AppTest`):**
   `tests.test_find_ui_workflow`, `tests.test_fnd_query_normalisation.SuggestionButtonTests`, `tests.test_find_import.FindImportTests.test_find_page_sends_the_search_to_the_chosen_case`, `tests.test_evidence_upload_cctv_integrity.UploadIntegrityTests.test_05_evidence_upload_ui_renders_all_three_capabilities`, `tests.test_evidence_check_fixes_20261205.PageFixes`, `tests.test_evidence_check_review_pdf_20261205.EvidenceCheckReviewPageTests`, `tests.test_pro_rules_pipeline.RulePipelineTests.{test_rule_editor_offers_only_applied_types_and_validates_json,test_rule_editor_builds_parameters_from_fields}`, `tests.test_pro_command_centre.{Areas,LiveFlow,Recorded,Alert}Tests`, `tests.test_pro_rtsp_robustness.PageTests`.
4. **Standalone Re-Run of `PageFixes` (Unsandboxed):**
   `.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_evidence_check_fixes_20261205.PageFixes -v`
5. **Isolated Real-Footage End-to-End Benchmark (Sandboxed):**
   `benchmark_parallel_upgrade.py` across `HOME_CASE_002`, `HOME_CASE_001`, `CRIME_CASE_002`, `PROTECT_CASE_001`.

---

## 12. Test Results & 13. Regression Results

| Check | Result | Exact Counts / Observations |
|---|---|---|
| `py_compile` (all 19 upgrade/test files) | **PASS** | Exit code `0`. |
| Backend Upgrade + Core Regression Suite | **PASS** | **`189` tests ran in `346.206 s` — `OK` (`0` failures, `0` errors, `0` skips)** — includes `10` new FIND NLP tests, `8` new Evidence Check tests, `11` new PROTECT NLP tests, and `160` existing regression/isolation/benchmark tests. |
| Combined Streamlit `AppTest` UI Batch | **PARTIAL / TIMING RACE** | **`24` tests ran in `60.823 s`: `23` passed, `1` transient Windows file-lock error** (`PageFixes.test_gatekeeper_refusal_is_a_clean_error` hit `PermissionError [WinError 32]` during `.unlink()` because `register_upload` background `FX` still held the temp `.mp4` handle). |
| Standalone `PageFixes` `AppTest` Re-Run | **PASS** | **`3` tests ran in `18.920 s` — `OK` (`0` failures, `0` errors)** (`test_gatekeeper_refusal_is_a_clean_error`, `test_mode_inputs_are_enforced`, `test_options_render_above_the_upload_tabs`). |
| Real-Footage `%TEMP%` Benchmark | **PASS** | Exited `0` in `2m 37s`; validated FIND cache speedup (`16.86s -> 1.20s`), Evidence Check Modes 1/2/3 on `CRIME_CASE_002`, and PROTECT MEVA alert persistence (`3` alerts). |
| Live DB Preservation (`database/*.db`) | **PASS** | All 4 SQLite hashes unchanged; `PRAGMA integrity_check = ok`. |

---

## 14. Known Limitations & 15. Remaining Work

- **Non-COCO FIND Objects Without `open_clip`:** Without owner approval to install `open_clip_torch` (or `YOLO-World` weights) inside `.venv`, open-vocabulary search (`allow_open_vocab=True`) relies on spatial-anchor ROIs, COCO container/electronics hints, and HSV/CIELAB/edge region proposals (`VISUAL_CANDIDATE`), not semantic zero-shot text-image embeddings. Accuracy on arbitrary small household clutter (e.g., thin golden spectacles on a patterned rug) is limited and requires human review.
- **Forensic Scope Limits:** Mode 3 aligns up to `DEFAULT_MAX_FRAMES = 108,000` frames; Mode 1/2/3 cannot verify pre-intake originality, camera/sensor identity (`PRNU`), wall-clock accuracy of self-reported `creation_time`, or content-based A/V lip sync. A re-encoded deletion preserving continuous timestamps can evade export-header checks (`evaluation/tamper_lab` historical finding).
- **PROTECT Operational Limits:** Notifications remain local-only (`SIMULATION_SANDBOX` / `LOGGED_LOCAL`, `C2`); no 24/7 background monitoring daemon or physical multi-camera RTSP hardware test was executed; NLP rules cover ONLY the 7 supported rule types and COCO object classes (`OBJECT_REMOVED`, `FACE_RECOGNITION`, `LICENSE_PLATE_OCR`, live audio rules remain unsupported).
- **Remaining Pre-Existing Repo State:** `AppTest` hangs inside Windows Restricted Sandbox (`BypassSandbox: true` required for Streamlit `AppTest`); `tests/test_platform_expansion.py` was not re-run in full due to pre-existing unrelated defects documented in `.agents/skills/reliability-testing-engineering/SKILL.md`.
- **Remaining Owner-Gated Decisions:** Approve `open_clip_torch` / local HuggingFace weight integration into `.venv` if semantic open-vocabulary FIND embeddings are desired beyond the current HSV/Lab + spatial + OSNet reranker, and build a labelled real-home precision/recall evaluation set for open-vocab queries.

---

## 16. Security and Forensic-Integrity Observations

An independent read-only security and reliability audit (`trace-security-reliability`) inspected all 16 source/UI/report files and identified 6 actionable items, all remediated and re-tested:
1. **`HIGH-1` (Remediated):** Separated `"EXACT_CLASS"` vs `"VISUAL_CANDIDATE"` in `ui/pages/find_workspace.py` so open-vocab attribute leads render as `"VISUAL / ATTRIBUTE CANDIDATES (ESTIMATED LEADS — NOT EXACT CLASS)"` rather than green `"EXACT CLASS"`.
2. **`HIGH-2` (Remediated):** Changed `threat_engine.py:_assemble_incident_record` from `"CONFIRMED_CROSS_CAMERA_TRANSIT"` (`0.92`) to `"POSSIBLE_TEMPORAL_ASSOCIATION"` (`C7`).
3. **`MEDIUM-1` (Remediated):** Escaped all `render_html(...)` user/session interpolations (`query_text`, `session_recording_name`, `session_camera_id`, `object_class`, `track_segment_id`) via `_html.escape()` in `ui/pages/find_workspace.py`.
4. **`MEDIUM-2` (Remediated):** Propagated CUDA OOM out of `search_object_in_video()` and mapped `analysis_status == "INTERRUPTED"` to `JOB_FAILED` in `_execute_find_job()`.
5. **`LOW-1` & `LOW-2` (Remediated):** Enforced non-empty `case_id` fail-closed in `standard_export_check.py` & `advanced_source_integrity.py`, added post-analysis SHA-256 re-verification (`hash_preserved_during_analysis`), sanitized cache/meta IDs before filename joining, and added `gpu_coordinator.release_cached_memory()` in `extract_simulation_frame`.
6. **Residual Note (`MEDIUM-3` — Existing Architecture):** `finder_engine.py` (`FIND_*_DIR`) and `protect_engine.py` (`PROTECT_*_DIR`) still hold module-level default directories resolved at import time unless overridden dynamically via `FindExecutionContext` / `embedding_cache.py` / `store.py` (covered cleanly by `TempDatabaseCase` path patching).

---

## Acceptance Criteria Scorecard

| Workstream & Acceptance Criterion | Status | Evidence & Distinction (Implemented vs Mocked / Simulated / Unverified) |
|---|---|---|
| **FIND:** Natural-language descriptions accepted | **PASS** | `nlp_query_parser.parse_find_query` + `find_workspace.py` (`10/10` unit tests + real `HOME_CASE_002` run). |
| **FIND:** Multi-attribute & color/shape parsing | **PASS** | HSV/Lab color, size, shape/edge detail, and feature extraction verified (`test_find_nlp_upgrade.py`). |
| **FIND:** Spatial & contextual clues handled | **PASS** | Preposition clause splitting + same-frame anchor bbox geometry (`on`, `near`, `beside`, `under`, etc.). |
| **FIND:** Retrieval returns ranked candidates | **PASS** | Multi-candidate composite score (`relevance_score`) with `detected_description`, `matching_attributes`, `spatial_evidence`, and limitations. |
| **FIND:** Existing Home FIND & `KI-21` preserved | **PASS** | `test_phase3a_find_reliability`, `test_fnd_query_normalisation`, `FindUiWorkflowTests`, `SuggestionButtonTests`, `FindImportTests` passed (`100%`). |
| **FIND:** No duplicate search module created | **PASS** | Integrated directly into `services/find/` and `ui/pages/find_workspace.py`. |
| **FIND:** FP/FN & performance benchmarked | **PASS** | Measured in synthetic `test_find_nlp_upgrade.py` (`test_01`, `test_08`) & real `HOME_CASE_002` (`16.86s` cold / `231.3 MB` VRAM -> `1.20s` cache hit). |
| **FIND:** Open-vocab vision-language semantic embeddings (CLIP/YOLO-World) | **PARTIALLY VERIFIED** | Pluggable `OpenVocabScorer` interface implemented + offline check verified; `open_clip` not installed in `.venv`, so non-COCO fallback uses anchor/color/contour proposals (`VISUAL_CANDIDATE`). |
| **INVESTIGATE:** All 3 modes available in Evidence Check | **PASS** | Mode 1, Mode 2, Mode 3 + Option B verified in backend (`8/8`) and Streamlit `AppTest` (`PageFixes` `3/3`, `test_05`). |
| **INVESTIGATE:** Mode 1 works without reference | **PASS** | Tested on `CRIME_CASE_002` and synthetic clips (`11` standalone characteristics + epistemic breakdown). |
| **INVESTIGATE:** Mode 2 configurable 11 characteristics & illustrative presets | **PASS** | Selective checkboxes, dropdowns, 4-state rows (`MATCH`, `DEVIATION`, `NOT VERIFIABLE`, `INCONCLUSIVE`), presets clearly non-universal. |
| **INVESTIGATE:** Mode 3 requires trusted original | **PASS** | Missing/invalid/self/non-cleared originals raise `ValueError` or return incomplete/inconclusive error; tested vs `CRIME_CASE_002` cut derivative. |
| **INVESTIGATE:** Hashes, immutability, reports preserved | **PASS** | Pre/post SHA-256 verified (`hash_preserved_during_analysis=True`), `report_generator.py` PDF test passed (`XML esc()` checked). |
| **PROTECT:** Manual dropdowns (`What would you like to monitor?`) work | **PASS** | Dynamic options from actual 7 `RULE_TYPE_HELP` types, COCO classes, configured cameras/zones (`test_protect_nlp_rules.py`, `test_pro_rules_pipeline`). |
| **PROTECT:** Natural-language input & unified structured rule schema | **PASS** | Method 1 + Method 2 produce identical `StructuredProtectRule` dictionaries verified on both prompt examples. |
| **PROTECT:** Invalid/unsupported/ambiguous rejected cleanly | **PASS** | `OBJECT_REMOVED`, `FACE_RECOGNITION`, bad hours (`25:00`, `start==end`), missing zones, and missing params rejected cleanly. |
| **PROTECT:** Mandatory operator approval before activation | **PASS** | `activate_structured_rule(..., operator_approved=False)` raises `ValueError`; UI requires explicit confirmation checkbox + button. |
| **PROTECT:** Existing detection & Alert Centre preserved (`RECORDED` simulation) | **PASS** | Real `MEVA G423` clip generated `3` `[SIMULATION]` alerts via `RULE-NLP-MEVA-01` -> `protect_alerts` (`SIMULATION_SANDBOX`); `Areas/Live/Recorded/AlertTests` passed. |
| **PROTECT:** Physical live multi-camera RTSP hardware alerting | **NOT TESTED** | No physical RTSP camera hardware tested; live tests used closed localhost timeouts/mocks and `RECORDED` MEVA simulation replay. |
