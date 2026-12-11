# PROTECT response-deadline crash: fix audit

Date: 11 December 2026. Status: **fixed and retested**, not committed.

## Summary

The PROTECT page crashed when a second alert passed its response deadline. The deadline processor gave every alert's timeout record the same ID, so the second record broke the table's unique key.

On a copy of the current case database, the crash happens on the first visit to ALERTS & RESPONSE. That database holds 8 simulation alerts that are past their deadline, so PROTECT is broken there today.

After the fix, the second-alert scenario passes in unit tests, in the page test and in the real app in a browser.

## Root cause

`storage/db_manager.py`, `check_and_process_escalation_deadlines()` (original line 3869):

```python
f"REV-TIMEOUT-{aid[:8]}"
```

The ID used only the first 8 characters of the alert ID. Generated alert IDs all start with the same 8 characters (`ALT-SIM-…`, `ALT-CAM-…`), so every timeout record got the same `review_id`. That ID is the primary key of `protect_review_history`.

What happened next:

1. The first overdue alert wrote `REV-TIMEOUT-ALT-SIM-` successfully.
2. The second alert tried to write the same ID and raised `sqlite3.IntegrityError: UNIQUE constraint failed: protect_review_history.review_id`.
3. The whole cycle ran in one transaction, so it rolled back and no alert in that cycle was escalated.
4. The page calls the processor on every load, without error handling, so every later load crashed the same way. It could not recover on its own.
5. If two alerts were overdue together, nothing was ever escalated. This is the state of the current case database.

### The same defect elsewhere

Found while tracing the workflow, and fixed in the same change:

| Function | Problem | Reproduced |
| --- | --- | --- |
| `approve_emergency_escalation` | `REV-EMERG-{alert_id[:8]}`: a second alert's emergency decision crashed. Repeating a decision on the same alert crashed on `escalation_id`. | Yes |
| `record_protect_acknowledgement` | The review ID was the alert prefix plus the time to the second, so acknowledging two alerts within one second crashed. | Yes |
| `check_and_process_escalation_deadlines` | An alert a person had already resolved was overwritten to ESCALATED when its old timer ran out. | Yes (RESOLVED became ESCALATED) |
| `update_protect_alert_status` | Acting on an alert that no longer exists raised a foreign-key error. | Yes |

## Files modified

| File | Change |
| --- | --- |
| `storage/db_manager.py` | Deadline processing rewritten as one transaction per alert (`_process_overdue_escalation`). New `EscalationProcessingError`. Unique review IDs in the acknowledgement and emergency functions. Duplicate and missing-alert handling. |
| `ui/views/protect/alerts.py` | A failure in deadline processing is shown on the page and logged, and the alerts are still listed. |
| `tests/test_protect_deadline_escalation.py` | New: 14 regression tests. |

Backups were made before editing, in `backup_protect_deadline_20261211_211749/` (both source files and a SQLite-API copy of the case database), with `MANIFEST.sha256`.

## How the fix works

- **One record per timer.** The review ID is `REV-TIMEOUT-{escalation_id}`. `escalation_id` is the primary key of the timer (`ESC-{alert_id}`), so the ID is unique and the same every time. The table's primary key now stops a genuine duplicate instead of rejecting distinct alerts.
- **Atomic, per alert.** Each overdue alert is processed in its own transaction opened with `BEGIN IMMEDIATE`. The timer is re-read inside the lock, so a timer another session has already processed is skipped. The escalation record, alert status, notification and history row are all written, or none are.
- **One failure does not block the rest.** Failures are collected, the other alerts are still processed, and `EscalationProcessingError` is raised afterwards with each failed alert and its error. The page shows that error and keeps working; the failed alert stays pending and is retried on the next load. The exception is not suppressed.
- **A person's decision is not overwritten.** If the alert is already acknowledged, resolved, marked false positive, escalated by a person, or has an emergency decision, the timer is closed as `CANCELLED_ALREADY_HANDLED` and the alert is left unchanged. Marking an alert read or under review does not stop the clock; only acknowledging does, as before.
- **Duplicates.** An identical repeat acknowledgement (same status, person and note) is recorded once; a new note is still a new entry. A second emergency decision on the same alert is ignored and the first stands.
- **Missing alerts** are ignored without writing anything.
- Notifications stay local (`SIMULATED` or `LOGGED_LOCAL`, never `DELIVERED`), as rule C2 requires.

## Database impact

- No schema change and no migration. Existing records were not deleted or rewritten.
- One new value appears in `protect_escalations.status`: `CANCELLED_ALREADY_HANDLED`. The column is free text, and the only code that reads this value is the page's display table.
- Timeout rows written by the old code (`REV-TIMEOUT-ALT-…`) are kept. A test confirms new rows are added beside them. The current case database has none.
- The live databases were not touched by this work: all 8 files match the hashes taken before it started.
- **What happens next time PROTECT opens on the real data:** the 8 overdue simulation alerts from 6–7 December will be escalated (8 status changes, 8 history rows, 8 sandbox notifications). This is the intended behaviour the crash was blocking. It was rehearsed on a copy, in the browser check below. To undo it, restore the backup copy of the database.

## Tests

### New regression tests: `tests/test_protect_deadline_escalation.py`

Against the code **before** the fix: 13 of 14 failed (10 errors, 3 failures). Only the single-alert test passed.
After the fix: **14 of 14 pass.**

| Required | Test |
| --- | --- |
| 1. One overdue alert | `test_1_one_overdue_alert` |
| 2. Two overdue alerts | `test_2_second_overdue_alert_in_a_later_cycle` |
| 3. Several in one cycle | `test_3_many_overdue_alerts_in_one_cycle`, `test_3b_history_written_by_the_old_code_is_kept` |
| 4. Repeated cycles | `test_4_repeated_cycles_add_nothing` |
| 5. Already-processed alerts | `test_5_alerts_a_person_already_handled_are_not_overwritten`, `test_5b_read_or_under_review_is_still_unacknowledged` |
| 6. Duplicate processing | `test_6_concurrent_processing_escalates_each_alert_once` (6 threads), `test_6b_alert_handled_between_the_scan_and_the_write`, `test_6c_duplicate_human_actions_are_recorded_once`, `test_6d_missing_alerts_are_ignored_without_writing` |
| 7. Rollback on failure | `test_7_a_failing_alert_rolls_back_completely_and_is_reported` (a trigger forces one alert's last write to fail) |
| 8. Page stability | `test_8_page_stays_usable_after_several_deadlines`, `test_8b_processing_failure_is_shown_and_alerts_stay_listed` (Streamlit AppTest) |

### Existing PROTECT and database suites

35 modules, run against isolated copies of the databases: **316 tests, all pass, 4 skipped.**

The 4 skips are in `test_platform_expansion` and are FIND tests that need Mixkit test videos not on disk. They are unrelated to this change. The rest of the project's test suite was not run.

## Reproduction and UI verification

All runs used copies of the databases in a scratch folder.

**Before the fix**

- Function level: the second alert raised `IntegrityError`, both on its own and alongside a first one. On the case-database copy, 8 overdue alerts gave a crash and nothing was escalated.
- Real app: Streamlit on a copy of the case database, opened in Chrome. ALERTS & RESPONSE showed `sqlite3.IntegrityError: UNIQUE constraint failed: protect_review_history.review_id`, with the same traceback seen while recording the tutorial.

**After the fix: real app in Chrome**

The alerts in the first check were given real 5-second deadlines and left to expire, not backdated.

| Check | Result |
| --- | --- |
| Empty instance: no alerts, then the first, then **the second** alert past its deadline, then 3 at once, then a reload | No exception at any step. Warnings showed 1, 1, 3, then none. The escalated count went 1, 2, 5, 5. |
| Two escalated alerts acknowledged one after the other | No exception; "Acknowledged" showed 2. |
| MONITOR, CONFIGURE and INTELLIGENCE tabs afterwards | Open without exceptions. |
| Database afterwards | 5 timeout rows, none duplicated. Notifications all `SIMULATED`. `integrity_check` ok, no foreign-key problems. |
| Copy of the real case database, first open | All 8 overdue alerts escalated, no exception. Reload added nothing. |
| Browser JavaScript errors | None |

The only server-log entry was a Windows `ConnectionResetError` from the test browser closing its connection, not an application error.

## Not verified

- Two separate app processes on one database. Concurrency was tested with 6 threads in one process; SQLite's write lock is the same mechanism in both cases.
- Speed with a large number of overdue alerts. Each alert is now its own short transaction.
- The full project test suite.

## Rollback

Copy `storage/db_manager.py` and `ui/views/protect/alerts.py` back from `backup_protect_deadline_20261211_211749/`, check them against `MANIFEST.sha256`, and delete `tests/test_protect_deadline_escalation.py`.
