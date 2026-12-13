# TRACE-AI presentation evidence (`demo_presentation/`)

Fictional demonstration cases for the TRACE-AI college presentation. **No real incident is depicted, no person is
identified, and no guilt is asserted.** Genuine recordings are stock or research footage of *staged* scenes, or
unrelated real photos and sounds used as stand-ins; every SYNTHETIC item says so in its file name.

| Case (as shown in TRACE-AI) | Module | Where |
|---|---|---|
| Missing Keys | FIND (HOME) | `FIND/Missing_Keys/` |
| Missing Wallet | FIND (HOME) | `FIND/Missing_Wallet/` |
| Jewellery Shop Theft (`INV-DEMO-JEWELLERY-SHOP-THEFT`) | INVESTIGATE | `INVESTIGATE/Jewellery_Shop_Theft/` |
| Residential Burglary (`INV-DEMO-RESIDENTIAL-BURGLARY`) | INVESTIGATE | `INVESTIGATE/Residential_Burglary/` |

Each investigation folder: `01_CCTV` (originals + additional cameras), `02_ALTERED` (controlled derivative),
`03_PHOTOS`, `04_AUDIO`, `05_WRITTEN` (narrative + witness statement, `.txt` and an image page).

## Documents in this folder
- `SOURCES_AND_PAIRS.md` - every source, licence, SHA-256, and each original/altered pair's recipe.
- `ACTUAL_RESULTS.md` / `.json` - what TRACE-AI actually returned when the analyses were run (copied, not edited).
- `FEATURE_COVERAGE.md` - feature-to-evidence matrix (PASS / PARTIAL / NOT READY) and pair outcomes.
- `PRESENTATION_GUIDE.md` - the step-by-step demonstration (no network needed).
- `manifest.json` - machine-readable provenance; `_sources/SOURCES_LOCK.json` pins the source hashes.

## How it was set up (repeatable, idempotent)
All scripts are in `tools/presentation_cases/` and use the normal TRACE-AI services (intake, Gatekeeper, custody).

```
.venv\Scripts\python.exe tools\presentation_cases\build_assets.py      # (already done) builds this folder
.venv\Scripts\python.exe tools\presentation_cases\seed_cases.py        # registers cases/evidence once
.venv\Scripts\python.exe tools\presentation_cases\run_analyses.py      # runs the real analyses once
.venv\Scripts\python.exe tools\presentation_cases\summarize_results.py # rewrites ACTUAL_RESULTS.md
```
Running `seed_cases.py` again registers nothing new (checked: sources, links, custody events and FIND rows
unchanged). `run_analyses.py` skips steps already recorded unless `--force`. Set `TRACE_AI_MASTER_DB`,
`TRACE_AI_UPLOAD_DIR`, `TRACE_AI_OUTPUT_DIR` (and the three auxiliary DB variables) to rehearse on a copy.

Originals in this folder are never modified; TRACE-AI registered its own copies (in `uploads/` and
`outputs/find_evidence/`). Database backups taken before every write step are in
`backup_presentation_readiness_20261206_182129/`.

## Licences in short
Mixkit stock video (Mixkit Free License), CAVIAR research CCTV (research use, cite the project), Wikimedia Commons
photos (CC BY 2.0 / CC BY-SA 2.0 / CC BY-SA 4.0 - attribution in `SOURCES_AND_PAIRS.md`), ESC-50 sounds (CC BY-NC 3.0,
non-commercial). Synthetic speech: Microsoft Edge neural TTS voices via `edge-tts`. Suitable for a non-commercial
college demonstration with attribution; do not redistribute the stock clips as standalone files.
