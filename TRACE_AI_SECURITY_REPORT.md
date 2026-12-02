# TRACE-AI security report

Scope: the local, single-user Streamlit application in this repository, reviewed on 2026-11-28.
TRACE-AI has no login by design (standing decision C1): anyone who can reach the server can use
it, so it must run on a trusted machine and network. Each finding is linked to the register in
`TRACE_AI_DEVELOPMENT_LEDGER.md` (section 3.8).

| Area | Status | Finding and evidence |
|---|---|---|
| Uploads: size, partial files, overwrite | Fixed, verified | Chunked writes with SHA-256 computed while writing; temporary `.tracepart` file; `fsync`; atomic rename; `TRACE_AI_MAX_UPLOAD_MB` (default 2048); never overwrites an existing file. Intake used to register a partial file under a SHA-256 its contents did not match. Tests: `test_m1_m2_find_jobs_and_uploads`. |
| Rejected uploads | Fixed, verified | Kept byte-for-byte in `outputs/quarantine/<date>/` with a record and an audit entry, not deleted (`test_m6_quarantine`). |
| Path traversal / unsafe names | Verified by review | Intake `safe_filename` keeps only the base name and `[A-Za-z0-9._-]`. FIND and PROTECT replace path separators and prefix a timestamp; stored names are prefixed with a hash or timestamp. |
| Deserialization | Verified by review | No `pickle.load`, `eval`, `exec`, `yaml.load` or `shell=True`. Direct `torch.load` calls use `weights_only=True`. YOLO weights come from the local file. |
| Script injection (XSS) | Fixed for all paths found | Legacy 3D viewer: hostile narrative text could close the `<script>` block and was placed into `innerHTML` raw. Hypothesis Lab and Document Forensics placed typed text into HTML unescaped. All fixed, with tests (`test_m14_viewer_escaping`, `test_m5_*`). The forensic 3D viewer and the graph viewer already escaped. No browser run was executed. |
| Cross-site request forgery | Fixed, verified (2026-11-29) | `enableXsrfProtection = true`. Browser checks on 2026-11-29 01:18-01:24 (owner-approved; scratch copies with empty data folders, Streamlit on localhost:8599, headless Chrome with its own temporary profile on 9333; both stopped gracefully, no process or port left): with XSRF on, Streamlit sets its XSRF cookie, a real browser upload is accepted (HTTP 204) and registered, and an upload without the token is refused with 403. With XSRF off (control) the same request gets 400, so the 403 comes from the XSRF check. On the real config copied from the working tree: case creation and selection, a CCTV upload into the selected case, its forensic examination (COMPLETED) and switching cases all work. Scripts `m0/xsrf_check.py`, `m0/xsrf_workflows.py`. |
| Investigation isolation | Fixed, verified | Phase 3C.2.x and this session: cross-case display and writes blocked in pages and services (`test_phase3c2_scoping`, `test_phase3c22_isolation`, `test_phase3c23_isolation`, `test_m5_*`). The **Investigator review** page still listed, edited, saved and exported every investigation's observations and the whole audit log; it is now limited to the selected case, with ownership re-checked on save (`test_m14b_review_scope_and_claims`). |
| Unsupported claims in the UI | Fixed, verified | Eight claims the code does not support were removed: the header said "ENCRYPTED" (nothing is encrypted); the audit log, intake register, originals and hash column were called "immutable"; recomputing a hash was said to "verify file authenticity" (it shows only that the file is unchanged since intake); enhancement copies were called "write-protected" with "hash chains for complete legal admissibility". A test scans `app.py` and `ui/` for these phrases. The unified forensic report also showed an invented "Authenticity score=100" (a relabelled assessment); it now states the assessment and that no anomaly does not prove a recording is genuine (`test_m6b_no_authenticity_score`). |
| Robustness: Settings page | Fixed, verified | Settings crashed with `NameError` for every selected investigation (a missing import in the transit-window section); found by a whole-code static scan, which now reports no undefined names (`test_m14c_accessibility`). |
| Robustness: interrupted jobs | Fixed, verified | A processing job left running by a stopped server blocked the same examination forever; interrupted jobs are now marked FAILED once per start-up (`test_m13_job_recovery`). |
| Database access | Verified | WAL, foreign keys, commit/rollback; worker threads bound to a captured database path (`scoped_master_db`, fail-closed). Parameterised queries in the reviewed paths. No encryption at rest. |
| RTSP credentials | Partial | Masked on screen, but stored in plain text in `protect_cameras.rtsp_url`. Encrypting them needs a key store and a data migration (needs approval). Use a camera account with view-only rights. |
| Secrets | Verified by review | No API keys or passwords in the code; no outbound notification services (PROTECT notifications are local only, C2). |
| Audit trail | Limitation, partly addressed (2026-11-29) | `audit_logs` is an ordinary table. The custody record (`chain_of_custody_events`) can now be **sealed**: a SHA-256 hash chain appended to a seal file and printed in PDF reports. Later edits, deletions or reordering of sealed events are detected. It is not a signature: someone who can rewrite both the database and the seal file can forge a pair, so keep exported reports elsewhere. |
| Report exports | Limitation | PDFs and CSVs are written to `outputs/reports` and offered for download without access control (single-user design). |
| Reviewer identity | Limitation (by decision) | Reviewer names are self-declared and stored as such; never shown as authenticated identities (C1/C3). |

## Recommendations, in order

1. Done (2026-11-29): XSRF protection is on and verified in a browser.
2. Bind the server to `localhost` (`server.address = "localhost"`) unless the machine is on an
   isolated network.
3. Encrypt stored RTSP credentials (needs a migration and a key-management decision).
4. If the project goes beyond the single-user demo: authentication, role-based access and a
   hash-chained audit log, which the current design leaves out on purpose.
