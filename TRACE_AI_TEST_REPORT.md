# TRACE-AI test report

Date: 2026-11-28. Machine: AMD Ryzen 7, 16 GB RAM, RTX 3050 Laptop GPU (4 GB), Windows 11,
Python 3.11.9. Every count below is copied from a test log; nothing is estimated.

## 1. How the suite is run

- **Command:** `python -B -X utf8 -m unittest discover -s tests -t . -v`
- **Where:** in a throwaway copy of the whole project, data included, made under the session
  scratchpad. Every absolute path to the real project stored in the copied databases is rewritten
  to point into the copy, and the copy is checked to keep **0** references to the real project.
  No test can reach the real evidence, databases or outputs.
- **Isolation inside the copy:** `tests/helpers.TempDatabaseCase` gives each test its own four
  temporary databases and upload/output folders. Some older suites copy the case database and
  read its contents, which is why the suite runs on a full copy and not on source code alone.
- **Single files** during development ran in a source-only copy (no databases). One older test,
  `test_trace_ai_2_0.test_07`, needs the copied case data and therefore fails there. It passes in
  the full copy.

## 2. Final result

### 2a. Final run (all changes)

| Item | Value |
|---|---|
| When | 2026-11-29, 01:31:26-01:43:02 (681 s), with XSRF protection on |
| Copy | clone `final12`: 24 731 files, 490 stored paths rewritten, 0 references to the real project |
| **Tests** | **412** |
| **Passed** | **408** |
| **Failed** | **0** |
| **Errors** | **0** |
| **Skipped** | **4** (missing video files, below) |
| Result line | `Ran 412 tests in 680.965s` / `OK (skipped=4)` |

All 115 tests added this session ran and passed, including the two real CUDA out-of-memory tests
on the GPU and the real-data page test (about 110 s of the run). The run started at 01:31, inside the 22:00-06:00 window in which `test_36` failed
before its fix; it now passes because it no longer reads the clock.

### 2b. Earlier full runs this session

| Run | Code | Tests | OK | Fail | Error | Skipped |
|---|---|---|---|---|---|---|
| 17:00-17:08 | after Milestones 0-3, 5, 7 | 343 | 339 | 0 | 0 | 4 |
| 17:23-17:30 | plus 6, 9, 12 | 355 | 351 | 0 | 0 | 4 |
| 17:32-17:37 | plus 14 (viewer) | stopped by the session ending: 253 reported ok, no summary, **not a result** | | | | |
| 22:21-22:31 | same code as 17:32 | 357 | 352 | 0 | 1 | 4 |
| 22:40-22:47 | plus 15 (FIND records), claims, review page, mentions, clock fix | 372 | 368 | 0 | 0 | 4 |
| 23:08-23:15 | plus saved graph views, accessibility, Settings fix | 384 | 380 | 0 | 0 | 4 |
| 23:18-23:26 | plus authenticity score, job recovery, real OOM test | 391 | 387 | 0 | 0 | 4 |
| 23:31-23:39 | plus speech regions, Evaluation page fix | 398 | 394 | 0 | 0 | 4 |
| 00:02-00:14 | plus the real-data page test | 399 | 395 | 0 | 0 | 4 |
| 00:27-00:39 | plus 3D viewer keyboard access, evidence identity view | 407 | 403 | 0 | 0 | 4 |
| 00:45-00:55 | plus the "Over time" graph tab | 410 | 406 | 0 | 0 | 4 |
| 01:00-01:12 | plus AV-SYNC (XSRF still off) | 412 | 408 | 0 | 0 | 4 |

The 22:21 error was in `test_platform_expansion.test_36`. The PROTECT engine deliberately calls an
intrusion between 22:00 and 06:00 local time a `SCHEDULE_ENTRY`, and the test never fixed the
hour, so it failed whenever the suite ran at night. This is an older, time-of-day-dependent test
defect, not a regression. The test now passes the hour it assumed (14:00), and the new `test_35b`
covers both sides of the rule (14:00 → ZONE_INTRUSION; 23:00 and 03:00 → SCHEDULE_ENTRY).

**Skipped (4, in every run):** `test_platform_expansion` needs video files that are not in the
repository: twice "Mixkit test video not found on disk" and twice "Required test videos not found
on disk".

## 3. Tests added this session (115)

Each was checked against the code before the change by putting the backed-up files into a scratch
copy. "Fails on the old code" shows the test detects the defect; "new function" means the old
code had nothing to test.

| File | Tests | What it verifies | On the old code |
|---|---|---|---|
| `test_m1_m2_find_jobs_and_uploads.py` | 13 | FIND: a cancel after completion is not a failure; job memory is bounded; streaming upload writes `.tracepart` then renames, hashes while writing, refuses oversize and empty files, never overwrites; intake never registers a partial file | Defect tests fail; one memory test is a measurement only (CPython already shares the upload buffer) |
| `test_m3_gpu_coordinator.py` | 10 | One GPU job at a time, CPU fallback after the wait limit, low-memory fallback, repeat on CPU after an out-of-memory error, nesting, FIND search uses the slot | New function; FIND/CCTV contention: peak 2 → 1 concurrent GPU jobs |
| `test_m5_forensic_status_and_protect_import.py` | 17 | Video test status from findings, not summary words (DEF-DF-03); PROTECT import needs a real case, has collision-free IDs, invents no box, track or confidence; Hypothesis Lab and Document Forensics scoped to the case, text escaped, no default case | Defect tests fail |
| `test_m6_quarantine.py` | 4 | Rejected uploads are kept unchanged in quarantine with a record and an audit entry | 3 fail; 1 passes on both |
| `test_m7_speech_provenance.py` | 6 | The Whisper model that actually ran is recorded; word timings stored; investigator vocabulary used (synthetic speech) | Defect tests fail |
| `test_m8_transcript_mentions.py` | 6 | Transcript search (whole words, translation included); rule-based mentions tied to segments; shared mentions; no invented names; ordinary words are not reference codes; Audio page limited to the case | 2 fail on the old code pattern; the rest are new functions |
| `test_m9_graph_metrics.py` | 5 | Closeness, link proposals (Adamic-Adar, proposal only), isolated evidence, metric meaning on the page | New function |
| `test_m12_protect_acoustic.py` | 3 | Simulation acoustic alerts only for measured impulses; no invented confidence; risk score without model confidence | 3 fail |
| `test_m14_viewer_escaping.py` | 2 | Legacy 3D viewer: hostile narrative text cannot close the script block or become markup | 2 fail |
| `test_m14b_review_scope_and_claims.py` | 4 | Investigator review shows, saves and exports only the selected case; no unsupported claims ("ENCRYPTED", "immutable", ...) in the UI | 3 fail; the save smoke test passes on both, as designed |
| `test_m15_find_job_records.py` | 4 | FIND status files; a real restart (a child process stops mid-search) is reported as INTERRUPTED; reused PIDs; nothing deleted | New function (4 errors) |
| `test_platform_expansion.py` `test_35b` | 1 | Intrusion category follows the given hour | New test |
| `test_m9b_graph_workspaces.py` | 6 | Saved graph views: round trip, versions instead of overwrites, case isolation, stale values dropped and reported; save, change and restore on the page without Streamlit warnings | 2 page tests fail on the old page; 4 cover the new module |
| `test_m14c_accessibility.py` | 6 | Text contrast at least 4.5:1, no endless animation and reduced motion respected, a text alternative for every image, review status shown by line style, the Settings page renders for a selected case | 5 fail; the contrast-helper control passes |
| `test_m6b_no_authenticity_score.py` | 2 | No invented authenticity score in the audit or the unified report (one runs a real examination) | 2 fail |
| `test_m13_job_recovery.py` | 3 | A job interrupted by a stop no longer blocks the same work; jobs of the running application are untouched; Settings lists only this case's jobs | 2 fail (DuplicateJobError, missing view); the control passes on both |
| `test_m15c_evaluation_page.py` | 2 | The Evaluation page lists only benchmark results and renders with a non-result JSON (glTF validator report) beside them | 2 fail with the production crash (`KeyError: 'suite'`) |
| `test_m7b_speech_regions.py` | 5 | Speech regions on a known-answer synthetic recording (2 sentences, 7 s of silence); per-region language `en`; no region in near-silence; no language guess under 1 s; the Audio page button saves regions and logs an audit entry | New function |
| `test_m15d_all_pages_real_data.py` | 1 | Every page for every investigation (144 renders) on a copy of the real databases and stored results | Fails with the old Evaluation code for all 6 contexts (`KeyError: 'suite'`) |
| `test_m11_viewer_keyboard.py` | 4 | 3D viewer: chips and event rows work with Tab and Enter/Space, the canvas takes focus and pans with the arrow keys, the evidence frame has `alt` (static check of the generated page) | 3 fail; the native-controls check passes on both |
| `test_m13b_evidence_identity.py` | 4 | One file's identity view: its own records only, another case's file refused, shown before any analysis, nothing for an unknown session case | 4 fail |
| `test_m9c_graph_over_time.py` | 3 | Evidence activity per recording and time bin, first and last sighting of tracked entities (known answers), and the "Over time" tab | New functions |
| `test_m10_av_sync.py` | 2 | Detections of the same CCTV file inside each of its speech regions (known answers, margin), shown on the Audio page without mixing in another recording | New function |
| `test_m3b_real_cuda_oom.py` | 2 | A real `torch.OutOfMemoryError` is recognised and the job is repeated on the CPU, with no GPU memory left held (skipped without CUDA) | Verifies existing behaviour with a real exception; passes on both |

## 4. Existing tests changed this session

| Test | Change | Why |
|---|---|---|
| `test_phase3c2_scoping` | Detection runs over all the case's recordings; one control expects `["KEYFRAME-ALPHA"] * 2` | Removed a timing-dependent flake; assertions not weakened |
| `test_trace_ai_2_0.test_04` | Passes an `investigation_id` | Services now refuse to file data under a default case |
| `test_platform_expansion.test_36` | `current_hour=14` | Time-of-day dependency (section 2b) |

## 5. What the tests do not cover

- Pages are tested with Streamlit's AppTest, which does not run the front end or the HTTP layer.
  XSRF was verified separately in an owner-approved browser check (2026-11-29, security report):
  upload accepted with the token, refused with 403 without it; case creation, selection, CCTV upload
  and examination work. 88 upload, intake and case-isolation tests pass with XSRF on.
- No labelled CCTV ground truth: FIND precision and recall on case footage are not measured.
- A real CUDA out-of-memory error could not be produced: on this machine an allocation of twice
  the card's memory spills into system memory. The CPU-retry path is tested with a real
  `torch.OutOfMemoryError` raised by PyTorch under a per-process memory cap.
- No physical RTSP cameras and no long-running stream soak test.
- No 10-, 30- or 60-minute recordings.
- Speech accuracy (WER) on real recordings is not measured; the vocabulary test uses synthetic
  speech.
