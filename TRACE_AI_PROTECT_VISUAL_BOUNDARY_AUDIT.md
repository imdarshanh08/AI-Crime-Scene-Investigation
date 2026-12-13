# TRACE-AI PROTECT — Visual Monitoring Boundaries Implementation & Acceptance Audit

**Date:** 2026-12-11  
**Project:** TRACE-AI — Forensic Command Console (`D:\CrimeInvestigationAI`)  
**Scope:** Parallel implementation, integration, security/reliability review, and live UI verification of **Polygon Monitoring Zones**, **Virtual Tripwires**, and **Dwell-Time Monitoring Zones** inside TRACE-AI PROTECT.

---

## 1. Executive Summary & Verification Classification

Every claim in this audit is strictly separated into:
- **IMPLEMENTED:** Production code and persistence layer present in workspace.
- **TESTED:** Verified via executed `unittest` modules (`114/114` tests passing after the final code edit) using `TempDatabaseCase` isolation.
- **VERIFIED IN RUNNING UI:** Verified against a live running Streamlit 1.67.0 server (`127.0.0.1:8598`) driven by headless Google Chrome (`playwright`) on an isolated `%TEMP%` database seeded with `CAM-SIM-01` and real campus surveillance video `Avenue_test_01.avi`, across a full two-server stop/restart cycle.
- **NOT VERIFIED:** Capabilities outside workspace scope or hardware availability (such as live physical RTSP camera hardware feeds).

| Capability / Component | Status Classification | Evidence Summary |
|---|---|---|
| Shared Normalized `[0..1]` 2D Geometry & `TrackContinuityBridge` | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `services/protect/boundary_geometry.py`; verified across `test_protect_polygon_zones`, `test_protect_tripwire`, `test_protect_dwell_zones`, and live canvas interaction |
| Additive SQLite `protect_boundaries` Table & CRUD (`schema_version = 19`) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `storage/db_manager.py`; tested in `test_storage`, `test_phase1_database_reliability`, `test_phase3c23_isolation`, `test_protect_boundaries_integration`, and cross-restart Chrome E2E |
| Workstream A: Polygon Monitoring Zones (`ENTER`, `EXIT`, `BOTH`) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `services/protect/polygon_zone_eval.py`; `12/12` unit tests + integration + Chrome creation, restart edit, and `Quick Sweep` alert generation |
| Workstream B: Virtual Tripwires (`A_TO_B`, `B_TO_A`, `BOTH`) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `services/protect/tripwire_eval.py`; `11/11` unit tests + integration + Chrome creation (`ui_editor_tripwire.png`) + NLP `VIRTUAL_TRIPWIRE` parsing |
| Workstream C: Dwell-Time Monitoring Zones (`dwell_threshold_sec > 0`) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `services/protect/dwell_zone_eval.py`; `9/9` unit tests + integration + Chrome creation (`ui_editor_dwell.png`) + `Quick Sweep` `DWELL_ZONE` alert in Alert Centre |
| Workstream D: Offline Interactive HTML5 Canvas Component | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `ui/components_boundary/__init__.py` & `frontend/index.html`; zero CDNs; `8/8` unit tests; Chrome canvas clicks synchronized `[0..1]` coords to Streamlit form |
| PROTECT → Configure → **Monitoring Zones** Editor & Rule Approval Workflow | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `ui/views/protect/configure.py` & `ui/pages/protect_workspace.py`; `Approve & Activate Monitoring Rule` enforced mandatory confirmation before saving rules |
| NLP Rule Configuration (`VIRTUAL_TRIPWIRE`, `DWELL_ZONE`, Polygon Direction, Boundary Linking) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `services/protect/nlp_rule_parser.py`; `11/11` tests in `test_protect_nlp_rules.py` + `3/3` in `test_protect_boundaries_integration.py` + Chrome `Interpret Instruction` preview |
| Alert Centre Receipt & Snapshot Overlay (`[SIMULATION]`, Local-Only C2) | **IMPLEMENTED / TESTED / VERIFIED IN RUNNING UI** | `Quick Sweep` on `Avenue_test_01.avi` generated `ZONE_INTRUSION` and `DWELL_ZONE` `[SIMULATION]` alerts visible in Alert Centre (`ui_alert_centre.png`) |
| Live Physical RTSP Camera Hardware Streams | **NOT VERIFIED** | Hardware camera stream not attached; `RECORDED / SIMULATION` previews and sweeps remain explicitly labelled |
| External Notification Delivery (`SMS/Email/Webhook`) | **NOT IMPLEMENTED / C2 GATED** | Notifications remain local-only (`SIMULATED` / `LOGGED_LOCAL`) per Standing Decision C2 |

---

## 2. Parallel Workstreams Executed

| Workstream | Owner / Agent | Scope | Status |
|---|---|---|---|
| **Foundation Architecture & Backups** | Coordinator + `trace-lead-architect` (`a481ad98`) | Pre-edit manifests, DB backup, shared `boundary_geometry.py`, additive `protect_boundaries` DDL/CRUD | Complete & Integrated |
| **Workstream A** | `trace-python-backend` (`d1b85bca`) | `PolygonZoneEvaluator` (`ENTER` / `EXIT` / `BOTH`, footpoint anchor, grace window, `entry_attempts`, cooldowns) | Complete (`12/12` pass) |
| **Workstream B** | `trace-cv-ai-engineer` (`931f0ebb`) | `TripwireEvaluator` (2-endpoint validation, `segments_intersect`, deadband jitter guard, `A_TO_B` / `B_TO_A` / `BOTH`) | Complete (`11/11` pass) |
| **Workstream C** | `trace-python-backend` (`a409161a`) | `DwellZoneEvaluator` (continuous dwell timing, reset on exit, tolerance guard, visit deduplication) | Complete (`9/9` pass) |
| **Workstream D** | `trace-frontend-uiux` (`5a110aae`) | Offline `<canvas>` + `postMessage` interactive boundary editor component (`ui/components_boundary/`) | Complete (`8/8` pass) |
| **Integration & Security Review** | Coordinator + `trace-security-reliability` (`26d7d67c`) | Engine integration (`protect_engine.py`, `threat_engine.py`, `nlp_rule_parser.py`, `configure.py`, `monitor.py`, `protect_workspace.py`), security remediation, regression & Chrome E2E | Complete (All review items resolved) |

---

## 3. Files Created & Modified

### Created
- `services/protect/boundary_geometry.py` — Normalized `[0..1]` validation, pixel scaling (`resolve_geometry_to_pixels`, `normalize_geometry`), bottom-center footpoint helper (`anchor_point_for_detection`), edge-inclusive float ray-casting (`point_in_polygon`), directional half-plane/segment checks (`signed_side`, `segments_intersect`, `tripwire_normal_arrow`), ephemeral single-camera `TrackContinuityBridge`, OpenCV overlay renderer (`draw_boundaries_on_frame`), and explicit 2D image-plane caveats (`IMAGE_PLANE_CAVEAT`).
- `services/protect/polygon_zone_eval.py` — `PolygonZoneEvaluator`, `VALID_TRIGGER_MODES`.
- `services/protect/tripwire_eval.py` — `TripwireEvaluator`, `validate_tripwire`.
- `services/protect/dwell_zone_eval.py` — `DwellZoneEvaluator`, `parse_dwell_zone`, `ParsedDwellZone`.
- `ui/components_boundary/__init__.py` — Component wrapper, `frame_to_base64_jpeg`, `make_fallback_preview_frame`, `sanitize_normalized_geometry`, `render_boundary_editor`.
- `ui/components_boundary/frontend/index.html` — Offline HTML5 `<canvas>` editor with normalized vertex click-draw, vertex handle dragging, A<->B swap, clear/undo/apply, and overlay preview (zero external CDN requests).
- `tests/test_protect_polygon_zones.py` — 12 unit tests.
- `tests/test_protect_tripwire.py` — 11 unit tests.
- `tests/test_protect_dwell_zones.py` — 9 unit tests.
- `tests/test_protect_boundary_editor.py` — 8 unit tests.
- `tests/test_protect_boundaries_integration.py` — 3 end-to-end persistence, Manual/NLP convergence, approval gate, and synthetic `.mp4` `process_protect_stream_sample` integration tests.
- `TRACE_AI_PROTECT_VISUAL_BOUNDARY_AUDIT.md` — This audit report.

### Modified
- `storage/db_manager.py` — Additive `_PROTECT_BOUNDARIES_DDL`, `_ensure_protect_boundaries_table()` invoked in `init_database()` (preserving `schema_version = 19`), and parameterized CRUD (`save_protect_boundary`, `get_protect_boundaries`, `get_protect_boundary_by_id`, `set_protect_boundary_enabled`, `delete_protect_boundary`).
- `services/protect/threat_engine.py` — Added `VIRTUAL_TRIPWIRE` (`65.0`), `LINE_CROSS` (`65.0`), and `DWELL_ZONE` (`60.0`) weights to `compute_incident_risk_score`.
- `services/protect/protect_engine.py` — Integrated `PolygonZoneEvaluator`, `TripwireEvaluator`, and `DwellZoneEvaluator` into `process_protect_stream_sample`; added `VIRTUAL_TRIPWIRE` & `DWELL_ZONE` to `RULE_TYPE_HELP` / `_RULE_KEYS` / `build_structured_rule` / `validate_structured_rule`; added `build_rule_spec_from_boundary` & `get_camera_preview_frame`; normalized `[0..1]` coordinate preservation in `parse_zone`/`parse_line`; boundary overlays in `extract_simulation_frame` and alert snapshots.
- `services/protect/nlp_rule_parser.py` — Enabled `VIRTUAL_TRIPWIRE` (with `A_TO_B` / `B_TO_A` / `BOTH` extraction) and `DWELL_ZONE`, added saved `protect_boundaries` name/location matching, inline line extraction, polygon direction extraction, and `boundary_id` propagation into `StructuredProtectRule`.
- `ui/views/protect/configure.py` — Renamed sub-tab 3 to `Monitoring Zones`, built the full visual boundary editor, synchronized normalized coordinate inputs, saved-boundary composite preview/table, Enable/Disable & Delete controls, structural-edit re-approval invalidation, and `Attach & Approve Monitoring Rule` workflow; added `key="protect_configure_subtab"`.
- `ui/views/protect/monitor.py` — Updated recorded replay frame caption to reflect active monitoring boundary overlays.
- `ui/pages/protect_workspace.py` — Stabilized banner/flash containers with `st.empty()` slots and added `key="protect_workspace_area_tab"` so reruns keep the operator on `CONFIGURE → Monitoring Zones`.
- `tests/test_protect_nlp_rules.py` — Updated `RULE_TYPE_HELP` expected list (`9` keys) and `"Monitoring Zones"` tab label check (existing security assertions in `test_pro_rules_pipeline.py` remained completely untouched).

*(No `FIND` or `INVESTIGATE` source files were modified.)*

---

## 4. Architecture & Integration Details

1. **Unified Coordinate Contract:** Boundaries saved in `protect_boundaries` store normalized `[0.0, 1.0]` image-plane points (`[[x, y], ...]`). Evaluators resolve `[0..1]` geometries to active frame pixel dimensions (`frame_w x frame_h`) on every frame, keeping boundaries aligned across preview sizes and video resolutions while supporting legacy pixel-space rule polygons transparently. All geometry carries explicit `IMAGE_PLANE_CAVEAT` disclosures avoiding uncalibrated physical-distance claims.
2. **Detection Anchor & Continuity:** People and ground objects use the bounding-box bottom-center footpoint `((x1 + x2) / 2, y2)`. Single-camera `TrackContinuityBridge` preserves logical continuity across short tracker ID switches/interruptions without performing biometric re-identification or creating person identities (Standing Decision `D8` compliant).
3. **Unified `StructuredProtectRule` + Mandatory Approval Invariant:**
   - **Boundary Visual Editor / Manual Form:** Saves geometry to `protect_boundaries` (`operator_approved=False` until explicit approval checkbox + `"Approve & Activate Monitoring Rule"` or manual `"Save Rule"` submission).
   - **NLP Assistant:** Converts natural-language monitoring instructions into the identical `StructuredProtectRule` format (`source_mode="nlp"`, `operator_approved=False`) and requires checkbox approval before persistence.
   - **Runtime Suppression Guarantee:** Standalone enabled boundaries without an enabled linked rule in `protect_rules` **never** emit alerts; disabling or deleting a linked boundary immediately suppresses/disables rule alerts on `process_protect_stream_sample`.

---

## 5. Database Backups & Live Database Preservation

- **Pre-Edit Source Backup Manifest:** `backup_protect_boundaries_20261211_160758/MANIFEST.sha256`
- **Pre-Edit SQLite Backup:** `database/backups/protect_boundaries_pre_20261211_160758/investigation_master.db` (verified readable, `PRAGMA integrity_check = ok`, `schema_version = 19`).
- **Post-E2E & Post-Test Live Database SHA-256 Verification (`Get-FileHash -Algorithm SHA256`):**
  - `D:\CrimeInvestigationAI\database\investigation_master.db` -> `B3FD30AF7524D51DDFFACEC45C929EC9198A16A4459B3F230D94EDB7A892D61B` *(unchanged)*
  - `D:\CrimeInvestigationAI\database\find_home.db` -> `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` *(unchanged)*
  - `D:\CrimeInvestigationAI\database\find_shop.db` -> `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` *(unchanged)*
  - `D:\CrimeInvestigationAI\database\protect_live.db` -> `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` *(unchanged)*

---

## 6. Automated Test Results (Executed After Final Edit)

All `15` test modules executed cleanly after the final code edits under `TempDatabaseCase` isolation (`0` failures, `0` errors, `0` skipped tests):

### Batch A — Backend, Evaluators, Integration & Database Suites (`91 tests in 53.716s — OK`)
| Module | Tests | Result | Scope Verified |
|---|---|---|---|
| `tests.test_protect_polygon_zones` | 12 | `OK` | Valid/invalid polygons, edge containment, footpoints, `ENTER`/`EXIT`/`BOTH`, continuity bridge, multi-zone/multi-subject, resolution scaling, cooldowns |
| `tests.test_protect_tripwire` | 11 | `OK` | 2-endpoint validation, `A_TO_B`/`B_TO_A`/`BOTH`, deadband jitter guard, cooldown re-crossing, endpoint bypass non-alert, continuity bridging, 360p/1080p scaling |
| `tests.test_protect_dwell_zones` | 9 | `OK` | Below/exact/above dwell thresholds, 50-frame duplicate suppression, exit reset & cooldown, short-gap continuity, untracked rejection |
| `tests.test_protect_boundary_editor` | 8 | `OK` | Component exports, offline HTML asset safety (no CDN), JPEG frame encoding, normalized coordinate clamping |
| `tests.test_protect_nlp_rules` | 11 | `OK` | Capability registry (`9` types, no `LINE_CROSS`/`OBJECT_REMOVED`), Manual/NLP convergence, mandatory approval gate, invalid/ambiguous rejections, end-to-end execution |
| `tests.test_protect_boundaries_integration` | 3 | `OK` | `protect_boundaries` CRUD + enable/disable + `schema_version=19`, Manual + NLP convergence for all 3 boundary types, multi-pass `.mp4` `process_protect_stream_sample` execution firing `ZONE_INTRUSION` (`ENTER` & `EXIT`), `VIRTUAL_TRIPWIRE`, `DWELL_ZONE`, and local notification compliance |
| `tests.test_pro_rtsp_robustness` | 10 | `OK` | RTSP URL credential masking & stream health probes |
| `tests.test_phase3c1_protect` | 2 | `OK` | Local notification `LOGGED_LOCAL` & tracker per-run lifecycle |
| `tests.test_m12_protect_acoustic` | 3 | `OK` | Acoustic simulation replay regression |
| `tests.test_pro_import_custody` | 2 | `OK` | Alert custody import & hashing |
| `tests.test_storage` | 7 | `OK` | Core DB commits, rollbacks, audit log invariants |
| `tests.test_phase1_database_reliability` | 5 | `OK` | AST uniqueness, WAL backup/restore, DB integrity |
| `tests.test_phase3c23_isolation` | 8 | `OK` | Migration 20 isolation & multi-case scoping |

### Batch B — Streamlit `AppTest` Suites (`23 tests in 53.012s — OK`)
| Module | Tests | Result | Scope Verified |
|---|---|---|---|
| `tests.test_pro_rules_pipeline` | 11 | `OK` | Manual `Rule Trigger Type` list (`list(RULE_TYPE_HELP)`), `Save Rule` parameter fidelity, dwell/re-entry breach count parity, per-pass cap, frame-level rules |
| `tests.test_pro_command_centre` | 12 | `OK` | PROTECT command centre tabs, Alert Centre triage actions, live camera validation, recorded case isolation, settings persistence |

---

## 7. Live Running UI & Recorded-Footage Chrome E2E Verification

Executed an end-to-end browser test (`task-1161`, exit code `0`) using headless Google Chrome (`playwright`) against two sequential isolated Streamlit servers (`http://127.0.0.1:8598/`, isolated `%TEMP%` DB and storage) loaded with `CAM-SIM-01` and real campus surveillance video `demo_evidence_library/PROTECT/PROTECT_CASE_002/camera_02/Avenue_test_01.avi`:

1. **Canvas Sync & Polygon Creation (`ui_editor_polygon.png`):**
   - Navigated `PROTECT → CONFIGURE → Monitoring Zones`, selected `Avenue_test_01.avi` preview, selected `Polygon Monitoring Zone`, cleared & clicked normalized polygon corners on the HTML5 `<canvas>`, clicked `Apply Drawing to Form`, verified `mz_coords_text` synchronized `0.1200,0.2500; 0.4500,0.2500; 0.4500,0.8800; 0.1200,0.8800`, and saved `Sidewalk Entry Polygon` (`BND-PO-M-01-9C2DCB`).
2. **Virtual Tripwire Editor (`ui_editor_tripwire.png`):**
   - Switched to `Virtual Tripwire (Directional 2-Point Line)`, selected `Both Directions`, interacted with the 2-endpoint canvas, and saved `Center Walkway Tripwire` (`BND-VI-M-01-78FD27`).
3. **Dwell-Time Zone Editor & Composite Overlay (`ui_editor_dwell.png`):**
   - Switched to `Dwell-Time Monitoring Zone (Polygon + Seconds)`, configured `1.0`s threshold, drew region, saved `Plaza Dwell Zone` (`BND-DW-M-01-B22B23`), and verified all 3 saved boundaries appeared together on the OpenCV composite overlay and summary table.
4. **Mandatory Approval & NLP Rule Preview (`ui_nlp_tripwire.png`):**
   - Linked and operator-approved monitoring rules for all 3 boundaries (`RULE-ZN-9C2DCB`, `RULE-TW-78FD27`, `RULE-DW-B22B23`).
   - Tested `Detection rules → Method 2 NLP` with `"Alert me when someone crosses the center walkway tripwire from A to B."`, confirming structured preview extracted `VIRTUAL_TRIPWIRE`, `CAM-SIM-01`, `center walkway tripwire`, and `Direction: A_TO_B`.
5. **Server Stop/Restart Persistence:**
   - Terminated Streamlit Server #1, started Streamlit Server #2 on the same isolated `%TEMP%` SQLite database, reopened `CONFIGURE → Monitoring Zones`, confirmed all `3` saved boundaries persisted, edited `Sidewalk Entry Polygon`'s description without structural rule invalidation, and re-saved.
6. **Recorded-Footage Pass (`Avenue_test_01.avi`) & Alert Centre (`ui_alert_centre.png`):**
   - Switched to `MONITOR`, ran **`Quick Sweep`** on real YOLOv8 detections (`30 frames sampled, 3 [SIMULATION] alerts, 8 suppressed by per-pass cap`), navigated to **`ALERTS & RESPONSE`**, and verified `4` unacknowledged `[SIMULATION]` alerts including both `ZONE_INTRUSION` (`Restricted Zone Intrusion (PERSON)`) and `DWELL_ZONE` (`Dwell-Time Zone Exceeded (PERSON)`), with zero browser `pageerror` or `[data-testid="stException"]` errors.

### Captured Verification Screenshots
- Polygon Editor & Saved State: `C:\Users\Misthi\.gemini\antigravity\brain\0b2794ed-3acb-41ea-a94e-42473db747b4\ui_editor_polygon.png`
- Virtual Tripwire Editor & Directional Normal Preview: `C:\Users\Misthi\.gemini\antigravity\brain\0b2794ed-3acb-41ea-a94e-42473db747b4\ui_editor_tripwire.png`
- Dwell-Time Zone Editor & 3-Boundary Composite Overlay: `C:\Users\Misthi\.gemini\antigravity\brain\0b2794ed-3acb-41ea-a94e-42473db747b4\ui_editor_dwell.png`
- NLP Virtual Tripwire Breakdown Preview: `C:\Users\Misthi\.gemini\antigravity\brain\0b2794ed-3acb-41ea-a94e-42473db747b4\ui_nlp_tripwire.png`
- Alert Centre After `Avenue_test_01.avi` Quick Sweep: `C:\Users\Misthi\.gemini\antigravity\brain\0b2794ed-3acb-41ea-a94e-42473db747b4\ui_alert_centre.png`

---

## 8. Runtime & Audit Errors Encountered & Resolved

| Issue Encountered During Verification | Root Cause | Resolution Applied |
|---|---|---|
| `cv2.error: Can't parse 'pt1'` in `_raise` (`protect_engine.py`) | Evaluators normalized detection boxes to float coordinates while `cv2.rectangle`/`cv2.putText` require ints | Cast bounding-box coordinates with `[int(round(float(v))) for v in det["box"][:4]]` in `_raise` |
| NLP tripwire boundary matching missed saved `VIRTUAL_TRIPWIRE` (`nlp_rule_parser.py`) | `_resolve_camera_and_zone` only checked `zone_coords` (empty for tripwires) and emitted `direction_mode` instead of `direction` | Added `_entry_coords()` checking `geometry`/`line_coords`/`zone_coords` and populated canonical `direction` parameter |
| Legacy `test_a_re_entry_is_counted_as_a_breach` regression (`1 != 2`) | `PolygonZoneEvaluator.breach_count` incremented only on fired alerts, whereas legacy `ZONE_INTRUSION` counted all zone entry attempts when initial dwell was < threshold | Added independent `entry_attempts` (`entry_count`) in `_ZoneSubjectState` / `_build_event` without altering `breach_count` semantics |
| Validation bypass for `SCHEDULE_ENTRY` with `boundary_id` (Security Audit High) | `elif norm_params.get("boundary_id"):` sat before `elif rtype == "SCHEDULE_ENTRY":` inside `validate_structured_rule` | Moved `boundary_id` lookup into an independent `if` block after the `if/elif rtype` chain |
| Structural boundary edit without re-approval (Security Audit Medium) | Updating a boundary already linked to a `rule_id` kept the rule active on edited geometry | Disabled linked rule and cleared `rule_id` on structural changes (`boundary_type`, `geometry`, `direction_mode`, `dwell_threshold_sec`, `target_classes`, `cooldown_sec`) until re-approved |
| `extract_simulation_frame` evaluated `default_poly` when only tripwire/dwell rules existed (Security Audit Medium) | Fallback `default_poly` triggered whenever `ZONE_INTRUSION` was absent even if other user rules existed | Restricted `default_poly` / `RULE-SIM-01` fallback to `active_zone_rule is not None or not had_configured_rules` |
| Streamlit rerun reset tabs from `CONFIGURE → Monitoring Zones` back to `MONITOR` | Variable banner/flash containers above `st.tabs(..., default="MONITOR")` shifted delta layout without tab keys | Wrapped banner/flash/opened-alert in `st.empty()` containers and added `key="protect_workspace_area_tab"` and `key="protect_configure_subtab"` |
| `DWELL_ZONE` save rejected `"requires dwell_threshold_sec > 0"` even with valid UI value | `_parse_geom_text` called `validate_boundary_geometry("DWELL_ZONE", ...)` without `dwell_threshold_sec` | Validated pure polygon geometry via `"POLYGON_ZONE"` inside `_parse_geom_text` before `Save Boundary`'s full validation |

---

## 9. Remaining Limitations & Unverified Capabilities

1. **Physical Live RTSP Camera Streams:** Not tested against external RTSP camera hardware (`LIVE` mode remains unverified on physical cameras). Recorded video replay is strictly separated from live streams and tagged `[SIMULATION]`.
2. **Uncalibrated 2D Image Plane:** All polygon, tripwire, and dwell boundaries operate strictly in normalized `[0..1]` 2D pixel coordinates without homography or physical-distance calibration.
3. **Per-Pass Cap (`MAX_ALERTS_PER_PASS = 3`):** Bounded sampling caps persisted alerts per sweep pass (e.g., `8 suppressed by the per-pass cap` during the 30-frame `Avenue_test_01.avi` sweep) to prevent UI/DB flooding; progressive/live passes evaluate frame windows sequentially.
4. **`Progressive Run` (`run_progressive_simulation`) Evaluator Parity:** While `Quick Sweep` / `_run_pass` (`process_protect_stream_sample`) runs the full stateful `PolygonZoneEvaluator`, `TripwireEvaluator`, and `DwellZoneEvaluator` pipelines, `extract_simulation_frame` remains focused on frame overlay inspection and zone-intrusion previewing.
5. **Single-Camera Continuity:** `TrackContinuityBridge` resolves short temporary tracking interruptions only within a single camera pass; cross-camera person tracking or facial identification remains intentionally unsupported (`D8` / `C7`).
