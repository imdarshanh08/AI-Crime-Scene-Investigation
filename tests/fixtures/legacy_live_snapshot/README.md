# Legacy live-data snapshot (test fixture)

Pre-cleanup copy of the four TRACE-AI databases, taken on 2026-12-01 18:02 with the SQLite backup API just before the
owner-approved demo-data cleanup (`backup_demo_cleanup_db_20261201_180251/sqlite_backup/`, SHA-256 in its MANIFEST).

`tests.helpers.isolate_real_database()` (used by `test_platform_expansion` and `test_trace_ai_2_0`) copies these
fixtures into a temporary folder instead of the live databases. Those legacy suites were written against the seeded
demonstration case INV-2026-HQ-0941 and the demo PROTECT cameras, which no longer exist in the live data. Keeping
the data here separates test data from application data; the tests' expectations are unchanged.

Never point the application at these files. The referenced media files are the existing ones under `uploads/` and
`outputs/` (nothing was deleted by the cleanup).
