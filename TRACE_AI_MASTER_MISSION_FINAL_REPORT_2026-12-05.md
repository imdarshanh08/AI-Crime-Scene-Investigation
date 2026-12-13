# TRACE-AI Master Mission — Final Report (2026-12-05)

Workspace `D:\CrimeInvestigationAI`, branch `main`, HEAD `78a86c6` (unchanged; **nothing committed or pushed**).
Detailed per-change log, backups and audit summaries: `TRACE_AI_MASTER_MISSION_TASK_LEDGER_2026-12-05.md`.
Validation artifacts: `outputs/benchmarks/mission_20261205/`.

## Final status
| Workstream | Status | One-line reason |
|---|---|---|
| A. Hybrid 3D reconstruction | **PARTIAL** | Root causes fixed and validated semantically; geometry still uncalibrated/schematic for hybrid CCTV; 2 of 4 R3D demo cases partial |
| B. Evidence Check A/B/C | **PASS** (1 item partial) | 22/24 audit defects + review finding fixed, browser-checked; A/B/C records still lack review/PDF integration |
| C. Audio alerted-segment comparison | **PASS** | Did not exist; implemented from real samples; tests + browser verified |
| D. Safe cleanup | **PASS** | Only proven-safe items removed, hashes logged; 4 items left for owner decision |
| E. Desktop demo library | **PARTIAL** | 28 cases built and hash-verified; 2 cases not yet run, 5 partial |
| Regression / acceptance | **PASS** | 777 tests OK, 4 known skips; DB integrity ok; live data unchanged |

## 1. Root causes and changes
**3D — "car hits a person inside a home".** Reproduced from stored session `RECON-EAB61187F6` (outdoor crosswalk CCTV, no narrative). It was not a Blender lighting/animation problem but four interpretation defects:
1. Scene setting was a UI default ("Room"), never derived from evidence.
2. `scene_spec` turned every non-vehicle object into a person, so the traffic light became the only rigged human.
3. The Blender compiler copied only the vehicle root, so all 19 vehicle tracks drove one car mesh that jumped around ("rushing car").
4. The narrative parser used substring matching ("car" in "carried"), had no negation, let the last entity carry over, and turned "hit" into "walks".

Fixes: whole-word/negation/role-aware parser with HYPOTHETICAL, non-animated interactions; objects keep their class and are never avatars; new `spec_validation.py` blocks vehicles in indoor presets unless a recorded override is given (also on cached GLBs); typed hybrid conflicts (SCENE_SETTING, ENTITY_CLASS, TIME_BASIS_UNSYNCHRONISED, PROXIMITY warning); per-vehicle Blender actions; projected CCTV positions are ESTIMATED (pixels OBSERVED); the viewer HUD reads the GLB class; the grid is labelled schematic.

**Evidence Check** ("Evidence upload" page, Options A/B/C):
- Mode 3 matched frames without alignment, so a re-encode, a trim or an unrelated camera all came out as HIGH concern. It now uses ordered alignment, reports trims as coverage, and returns INCONCLUSIVE below 50 % overlap.
- Mode 2 called any profile with a provenance string "verified". The profile is now SELF_DECLARED, hashed and retained.
- Option B handled bad JSON with a silent fallback or a crash, and said "no anomaly" when nothing was compared. Both are fixed.
- Option A ran a duplicate examination. It now reuses or queues the shared examination queue.
- Custody errors were swallowed; they are now recorded.
- UI: short tab labels, full-width case selector, mode-gated Run buttons, no tracebacks.

**Audio:** new `services/audio/segment_comparison.py` and an "Alerted segment inspection and comparison" section on the Advanced acoustic forensics page:
- native-rate decoding; resampling is explicit and recorded;
- min/max envelope from real samples; statistics on raw samples; normalisation is display-only;
- sample-wise difference only when rate, channels and length match;
- three labelled modes; never "trusted".

**Lead fixes:**
- Acoustic re-analysis no longer erases review verdicts (same event and case only).
- Case-scoped acoustic reads.
- Demo Lab radio closure bug (crashed every page after it).
- Accessibility captions.
- The legacy test fixture held `C:\` paths after the C:→D: move; isolated copies now point at temporary copies, never at real files.

## 2. Test results (actual)
| Run | Result |
|---|---|
| Baseline before changes | Ran 720: 2 failed, 4 errors, 4 skipped (all six pre-existing; root-caused and fixed) |
| **Final full regression** | **Ran 777, OK, 4 skipped (known fixture skips), 0 failures** |
| New tests | `test_r3d_semantic_scene` 20, `test_evidence_check_fixes_20261205` 19, `test_audio_segment_comparison` 16, `test_lead_fixes_20261205` 2 |
| Browser (isolated data clone, headless Chrome) | Evidence upload at 1920 and 1280: 0 clipped tabs, 0 exceptions, 0 console errors. Audio comparison: 8 flagged segments, real waveform (a chart-height defect found and fixed). 3D viewer: HUD class = GLB class |
| Real-evidence backend runs | Mode 3 VIRAT: 167 unmatched frames at 12.43–18.0 s (ground truth 180 at 12–18 s); Mode 1: 6.033 s gap at 11.97–18.0 s; Option B negative control: 10 properties agree |
| Database integrity | 7/7 `PRAGMA integrity_check = ok`; live data snapshot unchanged |

3D before/after (measured):
- Invented vehicles in narratives N1–N4: 4 → 0.
- Rigged non-persons: 1 → 0.
- Vehicles with their own mesh: 1/19 → 18/18.
- Room preset with vehicles: compiled → refused.
- Compile time 35.8 s → 19.7 s; GLB 1.10 → 1.32 MB.

Not measured: metric spatial error (no calibration for this footage).

## 3. Cleanup (all untracked; hashes in `backups/backup_master_mission_baseline_20261205/`)
Removed:
- `) {` (a stray shell output file);
- 3 `app_backup*.py` (byte-identical copies are in `backup_pre_repair_20261108/`);
- `runs/` and the stale root `__pycache__/`;
- `sandbox/` (174/175 byte-identical to kept files; the unique file was preserved).

Moved `Antigravity IDE.exe` (an installer) to `C:\Users\Misthi\Downloads\`. Added `.gitignore` entries for `*.db-wal`/`*.db-shm`.

Kept for owner decision: `outputs/user_*` frames, root `yolov8n.pt`, `outputs/test_clip_verify.mp4`, the legacy graph prototype (tracked).

## 4. Demo library
- **Location:** `%USERPROFILE%\Desktop\TRACE_AI_COMPLETE_DEMO_LIBRARY`.
- **Generator:** `tools/demo_library/build_demo_library.py`. Re-run it to re-verify hashes; expected results are in `cases.py`, actual results in `actual_results.json`.
- **Coverage:** 28 cases, 94 files, SHA-256 verified.
- **Status counts:** see addendum below.
  - PARTIAL: DF-TC09, PRO-TC01, INV-TC02, INV-TC03, R3D-TC02, R3D-TC04. FIND recall limits are disclosed in the FIND cases.
  - NOT YET RUN: INV-TC04 Option A on real footage, INT-TC01 end-to-end UI.
- The existing `TRACE_AI_FORENSICS_JURY_DEMO` was only read, never written. No datasets were downloaded.

## 5. Remaining limitations and next actions
1. Hybrid CCTV 3D still uses the uncalibrated projection: positions are schematic and vehicles can overlap. Next step: route CCTV modes through the calibration-aware `build_spec`.
2. SCENE_SETTING is not raised for an indoor narrative over outdoor CCTV when the preset is outdoor. The narrative victim is not placed as an entity.
3. Evidence Check A/B/C records have no review status or PDF/report integration (#17). Mode 3 thresholds are tuned on synthetic clips.
4. Acoustic re-analysis leaves stale higher-numbered events behind, and event ids use a 6-character prefix.
5. Run INV-TC04 and INT-TC01 through the UI before the jury session.
6. Physical RTSP, external notifications and authentication remain gated by design (C1/C2, Phase 5).
7. A stray probe process started by an audit agent (PID 2073, waiting on stdin, scratchpad only) was not killed; the agent lacked permission. End it manually if it is still running.

## Addendum 2026-12-06 (follow-up mission)
Done: Evidence Check review status + PDF (hash-chained append-only sidecar, self-declared reviewer, no schema change); calibration-aware CCTV 3D (old sessions unchanged: spec hash identical; no fabricated coordinates); DF-TC09 EXIF software-tag classification; R3D-TC02/TC04; INV-TC02 on real footage; INV-TC03 diagnosed (expectation was wrong, corrected from measurements). Independent review findings fixed.
Regression: 808 tests OK, 4 skipped; live data unchanged; nothing committed.
Demo library: 25 PASS, 1 PARTIAL (PRO-TC01: physical RTSP untested), 2 NOT RUN (INV-TC04, INT-TC01: to be run in the UI by the owner).
Limits: no camera calibration exists in any DB, so calibrated-vs-uncalibrated real comparison was not possible (calibrated path tested on a synthetic calibration only); Software-tag firmware classification is pattern-based and self-reported; `evaluation/realworld/image_forensics_bench.py` still counts any software tag as flagged; older A/B/C audit entries are not in the case audit-trail filter; 3D viewer HUD does not list unplaced persons.
