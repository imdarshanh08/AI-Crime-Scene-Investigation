# TRACE-AI — Consolidated Defect Register & Official Remediation Plan

**Updated:** 2026-11-27 (Aligned with Confirmed Decisions `C1`–`C7` and `SHOP` Mode)  
**Status:** Documentation & Plan Only — **Awaiting explicit user authorization before Phase 0 code/DB work.**

---

## 1. Confirmed Decisions Applied (`C1`–`C7`, `SHOP`)
- **`C4` (Evidence Classification):** Original pixel-level media observations = `OBSERVED`; YOLO detections = `ESTIMATED`; ByteTrack tracks = `ESTIMATED`; interpolated trajectories = `ESTIMATED` unless independently supported by direct observations. Four classes (`OBSERVED`, `ESTIMATED`, `INFERRED`, `HYPOTHETICAL`); approval never changes class; review status and conflict status remain independent.
- **`C1` / `C3` (Auth & Reviewer Identity):** Single-user college demo; use a self-declared reviewer name (never represented as authenticated identity); no login/auth infrastructure now.
- **`C2` (PROTECT Notifications):** Local-only (`LOGGED_LOCAL` or `SIMULATION_SANDBOX`, never `DELIVERED`); no SMS, email, webhook, police dispatch, or external emergency notification; external delivery remains gated in Phase 5.
- **`C5` / `C6` (3D Reconstruction):** Schematic room geometry and clearly labelled `HYPOTHETICAL` or `INFERRED` action annotations are permitted; never represent schematic geometry as measured geometry or hypothetical actions as CCTV-observed actions.
- **`C7` (Cross-Camera Association):** Existing footage may support tentative cross-camera associations with camera-specific track IDs and uncertainty; never claim verified cross-camera transit or invent paths without synchronized footage.
- **`SHOP` Mode:** Inactive / Coming Soon until a formal requirement brief is provided.

---

## 2. Contradictions Found Between Existing Instructions/Code & Confirmed Decisions
1. `ui/components_graph/cytoscape_viewer.py` (`classify_edge_epistemic`, `classify_node_epistemic`): promotes `Approved` AI edges/nodes to `OBSERVED` and uses 5 labels (`UNVERIFIED`, `CONFLICT`) instead of the 4 canonical classes + independent review/conflict fields (`C4`).
2. `services/reconstruction/scene_spec.py:252,258`: labels whole tracked entities (including unbacked dense-tracker samples) `"presence": OBSERVED` and states `"from measured floor speed"` on uncalibrated schematic scenes (`C4`, `C6`).
3. `ui/pages/find_workspace.py:539,602`: displays `"OBJECT FOUND — KEYS"` and `"Observed"` for proxy-class YOLO detections (`KI-21`, `C4`), and exposes active `SHOP` mode without a Coming Soon gate (`SHOP`).
4. `services/protect/protect_engine.py` / `storage/db_manager.py`: marks local-only notification rows `DELIVERED` (`KI-20`, `C2`).
5. `services/forensics/authenticity.py:9`: docstring claims `"court-admissible forensic reporting"`.
6. `.agents/skills/` mirrored docs (`trace-ai-system-architect/SKILL.md`, `reliability-testing-engineering/SKILL.md`, `engineering-standards.md`, `database-evidence-management/SKILL.md`) cite `.claude/skills/...` script paths and omit the `tests/helpers.py:20` top-level `db_manager` import warning.

---

## 3. Consolidated Defect Register (Updated with `C1`–`C7` & `SHOP` Resolutions)

| ID | Domain | Defect Summary | Sev | Evidence | Affected Files | Phase |
|---|---|---|---|---|---|---|
| `DEF-DB-01` | DB Safety | `storage/db_manager.py:2053` runs `init_database()` at module import time | **Critical** | `Code` | `storage/db_manager.py`, `core/config.py` | **Phase 0** |
| `DEF-DB-02` | DB Safety | `tests/helpers.py:20` imports `db_manager` before `TempDatabaseCase.setUp()` | **Critical** | `Code` | `tests/helpers.py` | **Phase 0** |
| `DEF-DB-03` | DB Safety | Test harness isolates only `MASTER_DB_PATH`, not the 3 auxiliary DBs or `uploads/`/`outputs/` | **High** | `Code` | `tests/helpers.py`, `core/config.py` | **Phase 0** |
| `DEF-DB-04` | DB Safety | 8 duplicate function definitions in `storage/db_manager.py` | **High** | `Reproduced` | `storage/db_manager.py` | **Phase 1** |
| `DEF-DB-05` | DB Safety | Destructive deletes erase observation review history (`KI-09`); WAL-aware backup/recovery helper needed | **High** | `Code` | `storage/db_manager.py`, `backup-recovery.md` | **Phase 1** |
| `DEF-DOC-01` | Skill Docs | `.agents/skills/` docs cite `.claude/skills/...` script paths | **Low** | `Code` | `.agents/skills/*/SKILL.md`, `engineering-standards.md` | **Phase 1** |
| `DEF-DOC-02` | Skill Docs | Missing `tests/helpers.py:20` import-side-effect warning in testing skill | **Medium** | `Code` | `.agents/skills/reliability-testing-engineering/SKILL.md` | **Phase 1** |
| `DEF-EI-01` | Integrity | `cytoscape_viewer.py` turns `Approved` into `OBSERVED` and uses 5 labels (`C4` violation) | **Critical** | `Code` | `ui/components_graph/cytoscape_viewer.py`, `engine.py` | **Phase 2** |
| `DEF-EI-02` | Integrity | `scene_spec.py:252,261` labels tracked/unbacked dense samples `OBSERVED` (`C4`, `KI-08`) | **Critical** | `Code` | `services/reconstruction/scene_spec.py`, `trajectory.py` | **Phase 2** |
| `DEF-EI-03` | Integrity | 4 inconsistent provenance vocabularies across graph, 3D, query engine | **High** | `Code` | `evidence_graph/`, `reconstruction/`, `cytoscape_viewer.py` | **Phase 2** |
| `DEF-EI-04` | Integrity | `acoustic_forensics.py:228-232` auto-approves `AMBIENT_NOISE_FLOOR` at `0.95` | **High** | `Code` | `services/audio/acoustic_forensics.py` | **Phase 2** |
| `DEF-EI-05` | Integrity | Hand-set confidences mixed with model/similarity scores (`KI-07`) | **High** | `Code` | `engine.py`, `protect/`, `forensics/`, `finder_engine.py` | **Phase 2** |
| `DEF-EI-06` | Integrity | Missing durable edge IDs, self-declared reviewer field (`C3`), and broken cross-camera endpoints (`KI-03`, `KI-09`) | **High** | `Code` | `track_association.py`, `engine.py`, `db_manager.py` | **Phase 2** |
| `DEF-GRF-01` | Graph | `load_case_data` loads `events`, `cross_modal`, `graph_relationships` unscoped (`KI-02`) | **Critical** | `Code` | `services/evidence_graph/engine.py` | **Phase 2** |
| `DEF-GRF-02` | Graph | `_Builder.edge` silently drops missing-endpoint edges (`KI-03`) | **High** | `Code` | `services/evidence_graph/engine.py` | **Phase 2** |
| `DEF-GRF-03` | Graph | `SUSPICIOUS_PROXIMITY` -> `LOCATED_NEAR`; `CROSSED_CAMERA` emitted for pending AI proposals (`C7`, `KI-16`) | **High** | `Code` | `services/evidence_graph/engine.py` | **Phase 2** |
| `DEF-GRF-04` | Graph | Hard-coded demo shortcuts, plain grid timeline, >400 truncation, eager centrality (`KI-17`, `KI-19`) | **Medium** | `Code` | `ui/pages/evidence_graph.py`, `cytoscape_viewer.py` | **Phase 2** |
| `DEF-FND-01` | FIND | Proxy synonym substitution (`keys` -> `remote`/`scissors`) & `"OBJECT FOUND"` / `"Observed"` (`KI-21`, `C4`) + `SHOP` Coming Soon gate | **Critical** | `Code` | `services/find/finder_engine.py`, `ui/pages/find_workspace.py` | **Phase 3** |
| `DEF-FND-02` | FIND | `load_model()` without `fresh=True` and frame skipping before `model.track()` | **High** | `Code` | `services/find/finder_engine.py` | **Phase 3** |
| `DEF-FND-03` | FIND | `0.5` similarity fallback & dead `return` at `L235-237` | **Medium** | `Code` | `services/find/finder_engine.py` | **Phase 3** |
| `DEF-DF-01` | Forensics | `authenticity.py:9` `"court-admissible"` docstring claim | **High** | `Code` | `services/forensics/authenticity.py` | **Phase 3** |
| `DEF-DF-02` | Forensics | `examination.py` hash mismatch does not quarantine `evidence_lifecycle` | **High** | `Code` | `services/forensics/examination.py`, `gatekeeper.py` | **Phase 3** |
| `DEF-DF-03` | Forensics | `_map_video_status` relies on fragile summary substrings | **Medium** | `Code` | `services/forensics/unified_orchestrator.py` | **Phase 3** |
| `DEF-R3D-01` | 3D Recon | `_thumb_b64` prefers annotated frame over `_raw`; keyframes lack SHA-256 (`KI-04`) | **High** | `Code` | `ui/components_3d/forensic_viewer.py`, `yolo_detector.py` | **Phase 4** |
| `DEF-R3D-02` | 3D Recon | `"measured floor speed"` on schematic scenes (`C6`, `KI-13`) & `scale 0` docstring mismatch | **Medium** | `Code` | `scene_spec.py`, `scripts/blender_compile_scene.py` | **Phase 4** |
| `DEF-R3D-03` | 3D Recon | Calibration keyed only by `camera_id` (`KI-05`); reconstructions lack DB table (`KI-14`) | **High** | `Code` | `calibration.py`, `storage/db_manager.py` | **Phase 4** |
| `DEF-R3D-04` | 3D Recon | Legacy `spec_from_events` uses path as `obs_id` (`KI-12`) | **Medium** | `Code` | `services/reconstruction/scene_spec.py` | **Phase 4** |
| `DEF-PRO-01` | PROTECT | `yolov8_weapons.pt` absent & `evaluate_weapon_candidates` uncalled | **High** | `Code` | `weapon_detector.py`, `protect_engine.py` | **Phase 4** |
| `DEF-PRO-02` | PROTECT | Local DB alerts/escalations falsely labelled `DELIVERED` (`C2`, `KI-20`) | **High** | `Code` | `protect_engine.py`, `storage/db_manager.py` | **Phase 4** |
| `DEF-GATED-01` | Gated | External notifications (`C2`), auth (`C1`), emergency dispatch, `SHOP`, `TRACE-AI CENTRAL` (`CEN-01..04`) | **Gated** | `Docs` | `protect_*`, `find_workspace.py`, unbuilt Central | **Phase 5** |

---

## 4. Dependency Map & Phased Remediation Plan
- **Phase 0 (Backup & 4-DB Isolation — Prerequisite for all later phases):** Verified backups of all 4 SQLite DBs (`+ -wal`), restoration validation (`PRAGMA integrity_check` & `foreign_key_check`), remove import-time `init_database()` (`DEF-DB-01`), fix `tests/helpers.py` (`DEF-DB-02`), isolate all 4 DBs + `uploads/`/`outputs/` (`DEF-DB-03`).
- **Phase 1 (DB Cleanup & Doc Sync):** Remove 8 duplicate functions in `db_manager.py` (`DEF-DB-04`), safe recovery & review-history preservation (`DEF-DB-05`), sync `.agents/skills/` script paths & `helpers.py` warning (`DEF-DOC-01..02`).
- **Phase 2 (Provenance & Evidence Graph):** Enforce `C4` (`OBSERVED` pixels only; `ESTIMATED` YOLO/ByteTrack/trajectories; independent review & conflict states; self-declared reviewer `C3`), 4-DB graph scoping (`DEF-GRF-01`), broken-edge reporting (`DEF-GRF-02`), `C7`-compliant tentative cross-camera semantics (`DEF-GRF-03`), lazy centrality & demo shortcut cleanup (`DEF-GRF-04`), `AMBIENT_NOISE_FLOOR` & confidence fixes (`DEF-EI-04..05`).
- **Phase 3 (FIND & Digital Forensics):** Fix `KI-21` synonym/proxy false claims & gate `SHOP` as Coming Soon (`DEF-FND-01`), `load_model(fresh=True)` & continuous ByteTrack (`DEF-FND-02`), honest no-match & similarity handling (`DEF-FND-03`), `authenticity.py` wording (`DEF-DF-01`), quarantine on `examination.py` hash mismatch (`DEF-DF-02`), structured severity mapping (`DEF-DF-03`).
- **Phase 4 (3D Reconstruction & PROTECT):** `_raw` unannotated frames + keyframe SHA-256 (`DEF-R3D-01`), schematic vs measured terminology (`C5`/`C6`, `DEF-R3D-02`), calibration scope `(source_id, w, h)` & reconstruction DB history (`DEF-R3D-03..04`), PROTECT weapon-model disclosure (`DEF-PRO-01`), truthful `LOGGED_LOCAL` / `SIMULATION_SANDBOX` statuses (`C2`, `DEF-PRO-02`).
- **Phase 5 (Gated — Separate User Authorization Required):** External notifications, authentication, real emergency dispatch, `SHOP` mode, `TRACE-AI CENTRAL` runtime, and verified cross-camera transit (requires synchronized footage).

---

## 5. Validation & Remediation Closure Addendum (Updated 2026-12-03)

Following the 2026-11-28/29 remediation sprints and the 2026-12-02/03 real-world validation campaign (isolated databases + Chrome UI + `MOT16`/`VisDrone`/`LibriSpeech`/`ESC-50`, keeping historical rows in Section 3 preserved above for auditability), the remediation state is:

- **Resolved & Verified in Runtime / Real-World Tests:**
  - `DEF-DB-01..05` (test DB/output isolation, WAL-safe handling, review preservation), `DEF-EI-01..06` (strict `C4` epistemic separation in Cytoscape/3D/FIND, self-declared reviewer `C3`, `AMBIENT_NOISE_FLOOR` fixed), `DEF-GRF-01..04` (case scoping, broken-edge reporting, `C7` tentative associations, lazy centrality, `srcdoc` `st.iframe` large-graph render fix up to `396` nodes / `3.7 MB`), `DEF-FND-01..03` (`KI-21` unsupported-class refusal + opt-in proxy, `SHOP` disabled/Coming Soon, live UI `F-01..F-07` verified), `DEF-DF-01..03` (court-admissibility removal, quarantine on mismatch, `T07` continuity + supplementary `Fix A+B` validated across `28` `tamper_lab` clips `0/8` FP & `20/20` det/loc plus `45` `MOT16-04/10/11` ablation clips), `DEF-R3D-01..04` (Blender 5.3 GLB compilation, WebGL playback verified), `DEF-PRO-02` (`C2` local-only `SIMULATED` / `SIMULATION_SANDBOX`, `0` external deliveries).
- **Remaining Defects / Honest Acceptance Gaps (Ranked by Severity):**
  1. **Critical / Gated (Phase 5 — `DEF-GATED-01`):** No authentication/RBAC (`C1`/`C3`), external alert delivery (`C2`), emergency dispatch, `SHOP` mode runtime, or `TRACE-AI CENTRAL` (`CEN-01..04`). Physical multi-camera RTSP hardware (`P-06` / `FIN-09`) remains **NOT EXECUTED** (simulation-only).
  2. **High (Security / Unresolved Model Gaps):** Plaintext RTSP credentials stored in `protect_cameras` (mitigated visually via `******` UI masking, still needs key-management migration); `DEF-PRO-01` weapon detector (`yolov8_weapons.pt`) absent and unverified; `ABANDONED_OBJECT` and `CONFRONTATION` (`PROTECT` `P-03`) verified only via unit checks and negative crowded `MOT16-09` frames (`0` FP) — no real altercation or unattended-baggage test video executed; `FIND` (`F-04`) belongings (`backpack`, `handbag`, `suitcase`) lack labelled real-world GT in `MOT16`/`VisDrone` (`F-03` low-light `MOT16-10` recall `0.4175` @ `step=5`).
  3. **Medium (Forensic / Boundary & Model Limits):** `T07` supplementary `Fix A+B` left 3 edge cases on `MOT16-04/10/11`: day-to-night bitrate jump (`MOT16-04->10` `T06 ENCODING_REGIME_CHANGE`), `delete_around_scene_cut` (`1/3`, nearby cut inflates local MAD scale), and subtle `MOT16-04` wide-shot `freeze_1.5s` / `0.5s` deletions; `RapidOCR` offline dependency missing (`document_forensics` regex verified via `ocr_text_override`); `FIND` `step=5` halves small-car recall vs `step=1` (`0.3297` vs `0.6595`).
  4. **Low (Remaining UI & Documentation Scope):** Live interactive Chrome UI clicks still unexecuted for `I-02` (Options A/B/C), `I-04` (Photo), `I-06` (Enhancement/Frame Examiner), `I-07` (Image Forensics), `I-08..I-10` (Audio priority 6), `I-11` (Coverage), `I-12` (Hypothesis Lab), `I-13` (Document Forensics), and `I-15` (`Cross-modal links` tab); `legacy_live_snapshot/*.db-{wal,shm}` sidecar files present in git untracked status.
