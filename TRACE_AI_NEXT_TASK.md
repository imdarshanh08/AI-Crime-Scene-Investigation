# TRACE-AI next task (handover, keep short)

**Latest (2026-12-05, Claude Code, workspace D:):** master mission done; read `TRACE_AI_MASTER_MISSION_FINAL_REPORT_2026-12-05.md`
and `TRACE_AI_MASTER_MISSION_TASK_LEDGER_2026-12-05.md`. Full regression: Ran 777, OK, 4 skipped. Nothing committed.
Next: (1) route hybrid CCTV 3D through calibration-aware `build_spec`; (2) SCENE_SETTING for indoor narrative vs outdoor
CCTV; (3) review/PDF integration for Evidence Check A/B/C records; (4) run demo cases INV-TC04 and INT-TC01 in the UI and
re-run `tools/demo_library/build_demo_library.py`. Older notes below are history.

Updated 2026-12-02 17:10 by Claude Code. Full history and evidence: the 2026-12-01/02 entries at the end of
`TRACE_AI_DEVELOPMENT_LEDGER.md`.

## Verified state (2026-12-02)
- **Full regression `final23` on current code: Ran 708, 704 passed, 0 failed, 0 errors, 4 skipped.**
- Phase 1 demo-data cleanup applied to live data (backup `backup_demo_cleanup_db_20261201_180251/`).
  - The app starts with no case; only CAM-SIM-01/RULE-SIM-01 remain in PROTECT; FIND history is kept.
  - Legacy suites now read the pre-cleanup fixture `tests/fixtures/legacy_live_snapshot/`.
  - Demo seeds only with `TRACE_AI_SEED_DEMO_FIXTURES=1`; demo loaders only with `TRACE_AI_DEV_TOOLS=1` (both set
    by `tests/helpers.py`).
- New page **Future Vision — TRACE-AI SENTINEL** (`ui/pages/future_vision.py`, content in `ui/future_vision/`).
  - Static roadmap: 38 innovations, 9 foundations, research, roadmap.
  - Anti-Crime flagship **CSEV — CCTV Sovereign Evidence Vault** (`ui/future_vision/content_csev.py`; tests
    `tests/test_csev_future_vision.py`). Future proposal only: no CSEV software, cloud or camera connection exists.
  - Browser-verified on desktop and mobile, including keyboard use.
  - Editing content: change `ui/future_vision/content_*.py` only; then run `tests.test_future_vision` and
    `tests.test_m14b_review_scope_and_claims`. The UI text must not use "immutable", "legal admissibility",
    "write-protected", "verifies file authenticity" or "ENCRYPTED".
- Nothing is committed (D4/D5).

## Open from the 2026-12-01/02 work
- Phase 2 (3D animation and reconstruction improvements) NOT started; it was assigned on 12-01.
  - Read `scripts/blender_compile_scene.py` (HumanTemplate; NLA tracks around lines 620-650; GLB export around line
    786) and `services/reconstruction/{scene_spec,blender_scene_compiler,trajectory}.py`.
  - The character asset is `outputs/blender_demo/human_civilian.glb` (required; do not delete).
- `find_v2` real-image FIND benchmark: the `visual-intelligence` agent stopped at the usage limit. Partial files are in
  `evaluation/find_benchmark/v2/` and `outputs/benchmarks/find_v2/`; unverified. Resume or re-run, then verify.
- The graph logs "graph input _case_protect_alerts unavailable: no such column: investigation_id" on every build
  (pre-existing).
- Hub empty-state copy says "Open a new case on the Evidence upload page" next to its own create form.

## Already done: do not redo
- Future Vision section (12-02); Phase 1 demo-data cleanup (12-01).
- Graph inspector actions: open the evidence record, original file, examination, PROTECT alert, FIND search, 3D,
  and the Audio page at a time (`ui/pages/evidence_graph.py:159-247`).
- PROTECT alerts and acoustic events on the timeline, by clock basis (`ui/pages/event_timeline.py:60-109`).
- FIND synthetic benchmark `find_v1` (`evaluation/find_benchmark/`, `outputs/benchmarks/find_v1/`).
- Stages B-H of the master prompt: UI, PROTECT command centre, audio intelligence, audio forensics, anonymous
  communication graph, FIND steps, video preview.
- Antigravity Evidence Upload package (Options A/B/C): preserved, with Gatekeeper gating added.

## In progress
- `find_v2` real-image FIND benchmark (`visual-intelligence` agent, started 17:20).
  - Owned files: `evaluation/find_benchmark/v2/`, `outputs/benchmarks/find_v2/`, `tests/test_find_benchmark_v2.py`.
  - Local data only: coco128 and Market-1501.
  - CLIP/SigLIP run only in `<USER_HOME>/trace-ai-tools/clip-eval-venv` with
    `HF_HOME=<USER_HOME>/trace-ai-tools/clip-eval-models` and `HF_HUB_OFFLINE=1`.
  - Verify its report independently, then record the results in the ledger and in `TRACE_AI_MODEL_EVALUATION.md`.

## Next implementation task (recommended)
**Evidence-integrity follow-ups from the 2026-12-01 review**: small, testable, in the evidence path.
1. Option A P2 (`services/upload_integrity/digital_forensics_workflow.py`, P2 block): reuse a completed
   examination (`forensic_store.latest_for_hash`) or queue one through the shared examination queue, instead of
   running a second synchronous 11-test examination beside the one `register_upload` queues. Set `context_ref` to
   the source id.
2. Speaker-file SHA check fails open: `services/evidence_graph/engine.py:301-305` and
   `services/audio/speaker_segments.py` `compare_speakers`. Require the file's sha256 and case to match the
   registered source.
3. `services/upload_integrity/store.py:91-103`: write a `custody_error` field and show it, instead of `pass`.
4. Option C reference profile (`advanced_source_integrity.py:264`): hash and keep the uploaded JSON; label it
   self-declared, never "verified" because of a provenance string.

Then, if time allows: show audio and upload examinations in the Evidence Library and reports (review M3).

Tests for each item:
- a target test;
- `tests.test_evidence_upload_cctv_integrity`, `tests.test_review_fixes_20261201`, `tests.test_grf_anonymous_comms`
  and `tests.test_phase3c2_scoping` on a data clone;
- a full regression only at the end of a batch.

## How to resume
1. Read the end of the ledger. For a fresh copy of the data: from
   `<TEMP>/claude/<session-id>/scratchpad/p3c22/`,
   run `python make_clone.py <name> new`, then `python -m unittest discover -s tests -t . -v` inside the clone. The
   scratchpad can be wiped by a reboot; `make_clone.py` is also backed up under `backup_*` if needed.
2. Before editing: `python scratchpad/m0/mkbackup.py <label> <files>`; patch exactly once and keep CRLF where the
   file has it.
3. Browser checks: start TRACE-AI from a data clone on 127.0.0.1:8599, then run
   `node <USER_HOME>/trace-ai-tools/qa/final.mjs <label>` (all routes, keyboard, states) and
   `final_wf.mjs` / `final_audio.mjs <wav>` (workflows). Stop the server afterwards; its exit notice is expected.

## Restrictions (unchanged)
- D8: no face, person or speaker identification, and no guilt labels.
- C1/C3: self-declared names only.
- C2: notifications LOGGED_LOCAL or SIMULATED, never DELIVERED; no external delivery.
- C4/D7: four epistemic classes; approval never changes the class.
- ByteTrack stays the default without new real-data evidence.
- No schema migrations, dependency installs into `.venv`, downloads, commits or deletions without the owner.
- XSRF stays on. `log_id=1975` untouched. taste-skill rejected.

## Decisions waiting for the owner
- Server bind `127.0.0.1` (KI-25).
- Changing the DDL default 'DELIVERED' (migration) and rewriting stored DELIVERED rows.
- RapidOCR install.
- Model installs into the project (diarization, spoof detection, CLIP/SigLIP integration, YOLO11).
- Additive tables: calibration, lifecycle outside cases, alert anchoring.
- `media_authenticity` retirement.
- RTSP URL encryption.
- Raising the `requirements.txt` floors (streamlit, pillow).
- 1 447 dangling cross-database references.
- Commits.
- Q1-Q6, Q9.

---

## Handover update — 2026-12-01 (Post-cleanup, Phase 2 3D, `find_v2` recovery)

- **Done & verified in this session:**
  1. **Live clean-state verification & Issues A/B/C:** Confirmed all 4 live DBs (`ok`, `0` FK violations, `investigations=0`, `evidence_sources=0`, `protect_cameras=1` [`CAM-SIM-01`], `protect_rules=1` [`RULE-SIM-01`]), verified Issue A (`source_id='50cc45dd49ff'` persisted in `dc1`), Issue B (`Forensic_Report_QA-P1-001_20261201_181320.pdf`), Issue C (`RECON-C9A98CFAE7.glb` playback), and stopped orphaned QA server processes cleanly.
  2. **Phase 2 3D kinematics, continuity & viewer (`backup_phase2_3d_20261201/`):** Updated [narrative_parser.py](services/reconstruction/narrative_parser.py), [scene_builder.py](services/reconstruction/scene_builder.py), [scene_spec.py](services/reconstruction/scene_spec.py), [blender_compile_scene.py](scripts/blender_compile_scene.py), and [detroit_viewer.py](ui/components_3d/detroit_viewer.py). Measured Blender 5.3.0 `Walk`/`Run`/`Idle` rig offsets, grounded shoes at `z=0`, added `last_location` inheritance + explicit narrative `props` placement, fixed `3rd-Person` target tracking, added `test_narrative_continuity_floor_contact_and_props_compile`, passed 8-module 3D batch (**49/49 OK**), and verified live Three.js E2E playback + `3rd-Person` switch with 0 console/page errors.
  3. **`find_v2` recovery & documentation:** Verified dataset manifest checksums (`--verify` -> OK) and `tests.test_find_benchmark_v2` (**22/22 OK**); recorded `Existing Synthetic/Benchmark Evaluation` T1/T2/T3 & VRAM metrics in [TRACE_AI_DEVELOPMENT_LEDGER.md](TRACE_AI_DEVELOPMENT_LEDGER.md) and [TRACE_AI_MODEL_EVALUATION.md](TRACE_AI_MODEL_EVALUATION.md) while keeping `.venv` and `<USER_HOME>/trace-ai-tools/clip-eval-models` untouched.
  4. **`final20` isolated clone regression:** **683 run — 670 OK, 4 skipped** (missing external Mixkit videos), **4 failures + 5 errors** (all 9 in legacy pre-cleanup-DB fixture tests `tests/test_platform_expansion.py` and `tests/test_trace_ai_2_0.py` expecting demo cases/sources removed in the `18:02:51` cleanup).
- **Recommended next tasks:**
  - Make legacy `tests/test_platform_expansion.py` (6 affected tests) and `tests/test_trace_ai_2_0.py` (3 affected tests) self-seed isolated synthetic cases/sources/cameras inside `setUpClass` so the full discovery suite passes cleanly against a clean empty live DB.
  - Decide whether to approve T3 Re-ID integration of **OSNet-x1.0 (MSMT17)** (Rank-1 `0.570`, `547.9 MB` peak VRAM) over FIND's HSV histogram baseline (Rank-1 `0.024`).
  - Continue remaining review backlog items above as authorized by the project owner.
