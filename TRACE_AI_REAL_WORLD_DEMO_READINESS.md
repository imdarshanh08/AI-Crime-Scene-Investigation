# TRACE-AI Real-World Demonstration Readiness Report

**Date:** `2026-12-06`  
**Evidence Library Root:** `D:\CrimeInvestigationAI\demo_evidence_library\` (`625.22 MB` across `51` files)  
**Production Databases Status:** **Unchanged** (`live_db_unchanged = True`, verified by pre/post SHA-256 across `database/*.db`; all validation runs executed in isolated `%TEMP%` directories)

---

## 1. Summary of Research & Phase 1 Code Audit

Before collecting any media, the existing `D:\CrimeInvestigationAI` codebase was inspected without modification across `app.py`, `core/config.py`, `services/find/finder_engine.py`, `services/detection/yolo_detector.py`, `services/forensics/`, `services/audio/`, `services/evidence_graph/`, `services/protect/`, `services/reconstruction/`, `storage/db_manager.py`, and existing validation/audit reports.

Key implementation constraints that governed evidence selection:
- **Accepted Upload Extensions (`core/config.py`, `ui/views/protect/monitor.py`):** Video `.mp4`, `.avi`, `.mov`, `.mkv`; Image `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`; Audio `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`. (Public `.webm` and `.mpg` archives are rejected by UI uploaders unless converted to an explicitly labelled `.mp4` derivative.)
- **Object Detection Taxonomy:** Active `yolo11s.pt` (`1280 px` on RTX 3050 CUDA via `services/gpu_coordinator.py`; `640 px` on CPU) detects **only the 80 COCO classes**. Unsupported household queries (`keys`, `wallet`, `spectacles`) are refused by default (`UNSUPPORTED_CLASS`, `KI-21` guard) unless opt-in `allow_proxy=True` is enabled.
- **FIND Scope:** `HOME` mode is active; `SHOP` mode is intentionally disabled (`INACTIVE / COMING SOON`).
- **Audio & Document Gaps:** `Faster-Whisper` (`tiny`/`base`/`small` on CPU) and `PANNs CNN14` (`Cnn14_mAP0.431.pth` on CPU) are installed; `RapidOCR` is **not installed** (waiting for owner approval); audio spoofing/ENF checks (`T08`) are `NOT_IMPLEMENTED`; far-field speaker diarization (`MFCC38 + KMeans`) has high error (`~70%` DER on AMI SDM).
- **PROTECT Scope:** `RECORDED` simulation replay (`ZONE_INTRUSION`, `CROWD_SURGE`, `CAMERA_TAMPERING`, `CONFRONTATION`, `SCHEDULE_ENTRY`, `WEAPON_LIKE` on COCO `knife`/`scissors`/`baseball bat`, `ABANDONED_OBJECT`) is implemented and verified in the local-only `SIMULATION_SANDBOX` (`C2`). Physical multi-camera `LIVE` RTSP hardware remains `NOT EXECUTED`, and `TRACE-AI CENTRAL` is unbuilt.

---

## 2. Recommended FIND Demonstration Cases (`HOME` Only)

| Case ID | Dataset & Source Category | Camera & Indoor Setting | Retained Footage & Reference Assets | Supported FIND Targets & Demo Goal |
|---|---|---|---|---|
| **`HOME_CASE_001`** | **MultiSensor-Home1** (`thanhhff/MultiSensor-Home1`, `RESEARCH DATASET RECORDING`) | 5 synchronized fixed home views (`View1`–`View3` retained; `320×240`, `29.97 fps`) | 6 `.mp4` clips (`01/03-View1..3-Part1`, `01/00-View1..2-Part2`, `01/16-View1-Part1`), `Home1-Layout.png`, `all_labels.json`, 2 derived reference crops (`tv`, `couch`) | Demonstrates exact COCO search (`book`, `tv`), HSV reference-photo ranking (`0.592`), multi-room camera views, and honest `UNSUPPORTED_CLASS` refusal on `keys`. |
| **`HOME_CASE_002`** | **Multiple Cameras Fall Dataset** (`chute23`, Université de Montréal DIRO, `RESEARCH DATASET RECORDING`) | Fixed wide-angle IP cameras (`cam1`, `cam2`, `720×480`, `120 fps`) in a living room (normal daily activities, no fall mattress sequence) | `UMontreal_chute23_cam1.avi`, `cam2.avi`, `technicalReport.pdf`, 3 derived reference crops (`suitcase`, `handbag`, `chair`) | Demonstrates person entering/moving belongings across a living room (`suitcase`: 12 hits `14.0–38.5 s`; `handbag`: 14 hits `0.0–20.5 s`, top similarity `0.658`). |

---

## 3. Recommended INVESTIGATE Real-Crime Cases

> **Honest Attribution:** All three cases below use genuine, publicly released municipal/police media (`REAL-WORLD CAMERA RECORDING`). They are publicly circulated official releases—not raw unredacted chain-of-custody masters—and all extracted segments or tamper-demo clips are stored separately as `CONTROLLED_DERIVATIVE` with dual SHA-256 provenance.

| Case ID | Documented Incident | Source Category & Provenance | Modalities Available | Unavailable Modalities (Explicitly Disclosed) |
|---|---|---|---|---|
| **`CRIME_CASE_001`** | **LAPD Critical Incident NRF022-22bb** — Hollywood Residential Burglary & Foot Pursuit (June 8, 2022, suspect Anthony Huapaya) | `REAL-WORLD CAMERA RECORDING` — Official LAPD release via Wikimedia Commons `Category:PD_LAPD` (`Public Domain`) | **Video:** Original `.webm` (`1920×1080`, `363.32 s`) + segment `.mp4` derivatives (`surveillance 1:28–3:18`, `bodycam1 3:18–4:44`, `TAMPER_cut_demo`)<br>**Audio:** Real 911 call `.wav` (`0:00–1:28`)<br>**Photos:** Derived scene stills (`.jpg`)<br>**Docs:** Official LAPD text summary | Separate downloadable LAPD PDF (`lapdonline.org` timed out / HTTP 403); camera-original JPEG stills. |
| **`CRIME_CASE_002`** | **Hollywood FL PD — T-Mobile Smash-and-Grab Burglary** (May 20, 2018, 4907 Sheridan St, Hollywood, FL) | `REAL-WORLD CAMERA RECORDING` — Hollywood Police Dept. / HCTV appeal via Internet Archive | **Video:** 2 genuine fixed indoor CCTV angles (`FrontLeft` `80.81 s`, `BackLeft` `77.74 s`, `640×360 @ 15 fps`) + 1 controlled tamper-cut `.mp4`<br>**Audio:** Appeal `.mp3` + `.wav` derivative (no speech)<br>**Photos:** Derived stills (`.jpg`)<br>**Docs:** Official Hollywood PD appeal summary | Standalone 911 call audio; official court/police incident PDF. |
| **`CRIME_CASE_003`** | **City of Enid PD — Brookside Car Burglaries** (Dec 13, 2019, Enid, OK) | `REAL-WORLD CAMERA RECORDING` — City of Enid Police Dept. Crime Stoppers release via Internet Archive (`enidok-Crimestoppers_12_15_19`) | **Video:** Untouched `.mp4` (`854×480 @ 29.97 fps`, `59.82 s`)<br>**Audio:** `.mp3` + `.wav` derivative<br>**Photos:** `.png` title/scene graphic<br>**Docs:** Appeal text summary | Standalone police incident report PDF & raw 911 audio (MuckRock FOIA API returned `HTTP 401`; DocumentCloud/MuckRock web pages returned `HTTP 403` to automated download). |

---

## 4. Recommended PROTECT Demonstration Cases

| Case ID | Dataset & Source Category | Cameras & Scenario | PROTECT Capabilities Demonstrated |
|---|---|---|---|
| **`PROTECT_CASE_001`** | **MEVA** (`mevadata-public-01` S3, Kitware/IARPA, `RESEARCH DATASET RECORDING`, `CC BY 4.0`) | `MEVA-G423` (`1920×1072`, `300.07 s`) & `MEVA-G424` (`1920×1080`, `300.23 s`), synchronized `2018-03-10 11:55–12:00` school entrance/perimeter | Multi-camera outdoor perimeter & entrance monitoring (`ZONE_INTRUSION` for `person`/`car`/`truck`/`backpack`, `CROWD_SURGE`, `SIMULATION_SANDBOX` local alerts). |
| **`PROTECT_CASE_002`** | **CUHK Avenue** (`RESEARCH DATASET RECORDING`, Academic / Non-Commercial) | `Avenue_train_01.avi` (normal baseline, `54.56 s`) + `Avenue_test_01/02/03.avi` (`640×360 @ 25 fps`) + controlled `Avenue_test_01_DERIVATIVE_TAMPER_blackout_demo.avi` | Normal-vs-anomaly walkway comparison, `ZONE_INTRUSION`, and `CAMERA_TAMPERING` blackout alerting in `RECORDED` mode. |

---

## 5. Direct Download Links

*(All non-YouTube direct repository/archive URLs; exact file-level SHA-256 hashes are in `TRACE_AI_DEMO_CASE_CATALOG.md` and `demo_evidence_library/SOURCE_REGISTRY/SHA256_MANIFEST.csv`.)*

- **FIND `HOME_CASE_001` (`MultiSensor-Home1`):** `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/resolve/main/MultiSensor-Home1.zip` (HTTP Range extracted), `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/resolve/main/Home1-Layout.png`, `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/raw/main/all_labels.json`
- **FIND `HOME_CASE_002` (`Multiple Cameras Fall Dataset`):** `https://www.iro.umontreal.ca/~labimage/Dataset/chute-zip/chute23.zip` (HTTP Range extracted), `https://www.iro.umontreal.ca/~labimage/Dataset/technicalReport.pdf`
- **INVESTIGATE `CRIME_CASE_001` (`LAPD PD`):** `https://upload.wikimedia.org/wikipedia/commons/7/7f/Armed_burglar_shot_being_chased_by_LAPD_in_Hollywood_streets_%288_June_2022%29.webm`
- **INVESTIGATE `CRIME_CASE_002` (`Hollywood FL PD`):**
  - `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left.mp4`
  - `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_Back_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_Back_Left.mp4`
  - `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left.mp3`
- **INVESTIGATE `CRIME_CASE_003` (`City of Enid PD`):**
  - `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.mp4`
  - `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.mp3`
  - `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.png`
- **PROTECT `PROTECT_CASE_001` (`MEVA`):**
  - `https://mevadata-public-01.s3.amazonaws.com/drop-4-hadcv22/2018-03-10/12/2018-03-10.11-55-00.12-00-00.school.G423.r13.avi`
  - `https://mevadata-public-01.s3.amazonaws.com/drop-4-hadcv22/2018-03-10/12/2018-03-10.11-55-07.12-00-07.school.G424.r13.avi`
  - `http://mevadata.org/resources/MEVA-data-license.txt`
- **PROTECT `PROTECT_CASE_002` (`CUHK Avenue`):** `https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip` (HTTP Range extracted), `https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip`

---

## 6. File-Level Source & Licence Summary

- **`CC BY 4.0`:** `MultiSensor-Home1` (`HOME_CASE_001`), `MEVA` (`PROTECT_CASE_001`).
- **`Public Domain`:** LAPD `PD LAPD` release (`CRIME_CASE_001`).
- **`Public Municipal Police Appeal`:** Hollywood FL PD / HCTV (`CRIME_CASE_002`), City of Enid PD (`CRIME_CASE_003`).
- **`Academic / Non-Commercial Research`:** Université de Montréal `Multiple Cameras Fall Dataset` (`HOME_CASE_002`), `CUHK Avenue` (`PROTECT_CASE_002`).
- Complete per-file attribution, URLs, byte sizes, and SHA-256 digests are recorded in `demo_evidence_library/SOURCE_REGISTRY/LICENCE_REGISTER.md` and `SHA256_MANIFEST.csv`.

---

## 7. Case-to-Feature Mapping

| TRACE-AI Feature | Primary Demo Case(s) | Exact Workflow Demonstrated |
|---|---|---|
| `FIND` — HOME Object Search & Reference Similarity | `HOME_CASE_001`, `HOME_CASE_002` | Search `book`/`tv` (`HOME_CASE_001`), `suitcase`/`handbag` (`HOME_CASE_002`) with derived reference crops |
| `FIND` — `KI-21` Unsupported Query Refusal | `HOME_CASE_001` | Search `keys` (`allow_proxy=False`) -> honest `UNSUPPORTED_CLASS` refusal |
| `INVESTIGATE` — Intake, SHA-256 & Custody | `CRIME_CASE_001/002/003` | Upload/register real police MP4/WAV/JPG -> SHA-256 + `INTAKE` custody events |
| `INVESTIGATE` — Multi-Angle CCTV Tracking | `CRIME_CASE_002`, `CRIME_CASE_001` | `FrontLeft` + `BackLeft` fixed CCTV (`CRIME_CASE_002`); surveillance + bodycam (`CRIME_CASE_001`) |
| `INVESTIGATE` — Video Tamper Detection (`T07` + Option C Mode 3) | `CRIME_CASE_002`, `CRIME_CASE_001` | Untouched `CAM_FrontLeft.mp4` (`NO_ANOMALY`) vs 4s cut `FrontLeft_TAMPER_cut_demo.mp4` (`HIGH FORENSIC CONCERN`) |
| `INVESTIGATE` — Audio ASR (`Faster-Whisper`) & Integrity | `CRIME_CASE_001` | Real 911 call (`19` speech segments transcribed verbatim, plus splice/redaction audio exam) |
| `INVESTIGATE` — Evidence Graph & PDF Report | `CRIME_CASE_001/002/003` | Case-scoped graphs (`198`/`85`/`37` nodes) + custody-sealed PDFs (`20–30 KB`) |
| `PROTECT` — Perimeter Intrusion & Crowd Surge (`RECORDED`) | `PROTECT_CASE_001` | `MEVA-G423` (`1920×1072`) zone intrusion & crowd surge in `SIMULATION_SANDBOX` |
| `PROTECT` — Normal vs Anomaly & Camera Tampering (`RECORDED`) | `PROTECT_CASE_002` | `Avenue_train_01.avi` vs `Avenue_test_01.avi` vs `blackout_demo.avi` |

---

## 8. Actual Validation Results (Isolated `%TEMP%` DBs)

All runs below executed against the real TRACE-AI services inside temporary `%TEMP%` directories on `2026-12-06`; live `database/*.db` SHA-256 hashes remained identical before and after.

### FIND
- **`HOME_CASE_001` (`MSHome1_01_16-View1-Part1.mp4`, stride `15`, `24.46 s` total):**
  - Query `"book"`: `found=True`, `1` appearance at `7.51 s`, `COMPLETED`.
  - Query `"tv"` + `HOME_CASE_001_DERIVED_REF_tv.jpg`: `found=True`, `88` appearances, `ref_used=True`, `first_sim=0.592`.
  - Query `"keys"` (`allow_proxy=False`): `found=False`, `status=UNSUPPORTED_CLASS` (*"Unsupported object class: 'keys'..."*).
  - *Observed limitation:* `320×240` resolution missed smaller handheld items (`cell phone`, `cup`).
- **`HOME_CASE_002` (`UMontreal_chute23_cam2.avi`, stride `60`, `27.21 s` total):**
  - Query `"suitcase"` + `HOME_CASE_002_DERIVED_REF_suitcase.jpg`: `found=True`, `12` appearances (`14.0–38.5 s`), `top_sim=0.337`.
  - Query `"handbag"` + `HOME_CASE_002_DERIVED_REF_handbag.jpg`: `found=True`, `14` appearances (`0.0–20.5 s`), `top_sim=0.658`.
  - *Observed limitation:* `cam1.avi` showed a `bicycle` false positive on an indoor object in preliminary frame probing, and OpenCV/FFmpeg logged two harmless `mpeg4` macroblock decode warnings on `cam2.avi`.

### INVESTIGATE
- **`CRIME_CASE_001` (`INV-LIB-CRIME-001`, full run `896.47 s`; fast graph-verified run on `5.0 s` interval):**
  - **CCTV (`surveillance_1m28s_3m18s.mp4`, `2.0 s` interval):** `254` observations (`annotated_exists=True`); `bodycam1`: `171` observations (`annotated_exists=True`). At `5.0 s` interval on `surveillance`: `100` observations (`72` `car`, `21` `person`, `6` `truck`, `1` `suitcase`).
  - **Forensics:** `primary_11test` on `surveillance_1m28s_3m18s.mp4` returned `HIGH_CONCERN` (`2 strong SPLICE_INDICATOR` due to LAPD compilation cuts inside the surveillance segment); `Option C Mode 3` (`TAMPER_cut_demo` vs `surveillance`) returned **`HIGH FORENSIC CONCERN`**.
  - **Audio (`911_call_0m00s_1m28s.wav`):** `examine_audio` returned `HIGH_CONCERN` (consistent with LAPD redaction edits); `Faster-Whisper base` produced **`19` speech segments** (e.g., *"Hi. Thank you so much for answering. I have a property on Paramount Drive, not too far from your station, and I had an Airbnb..."*).
  - **Photo (`surveillance_t15s.jpg`):** `run_image_forensic_audit` completed (`ela_p95=2.0`).
  - **Graph & PDF:** `198` nodes, `295` edges (`0` contradictions, `0` broken references); PDF `29,923` bytes (`20,822` bytes on `5.0 s` sample).
- **`CRIME_CASE_002` (`INV-LIB-CRIME-002`, `267.32 s`):**
  - **CCTV (`2.0 s` interval):** `CAM_FrontLeft.mp4` -> `16` observations (`6 person`, `6 cup`, `2 microwave`, `1 dog`, `1 cat`); `CAM_BackLeft.mp4` -> `46` observations (`7 person`, `26 oven`, `12 tv`, `1 cat`). **Honest FP finding:** dark glass-shatter/retail counter lighting at `640×360` caused `oven`/`tv`/`cup`/`microwave`/`dog`/`cat` false positives alongside genuine `person` detections.
  - **Forensics:** `primary_11test` on untouched `CAM_FrontLeft.mp4` -> **`NO_ANOMALY`** (clean negative baseline); `Option C Mode 3` (`FrontLeft_TAMPER_cut_demo.mp4` vs `CAM_FrontLeft.mp4`) -> **`HIGH FORENSIC CONCERN`**.
  - **Audio (`CAM_FrontLeft.mp3`):** `examine_audio` -> `INCONCLUSIVE`, `0` Whisper segments (silent/non-speech audio stream).
  - **Photo (`FrontLeft_t15s.jpg`):** `ela_p95=5.0`.
  - **Graph & PDF:** `85` nodes, `144` edges (`0` contradictions, `0` broken references); PDF `26,761` bytes (`19,820` bytes without audio).
- **`CRIME_CASE_003` (`INV-LIB-CRIME-003`, `305.99 s`):**
  - **CCTV (`2.0 s` interval):** `EnidPD_Crimestoppers_12_15_19.mp4` -> **`28` observations (`20 car`, `8 person`)**, zero false-positive classes.
  - **Forensics:** `primary_11test` -> `HIGH_CONCERN` (`45` strong indicators from Crime Stoppers broadcast title-card/scene transitions).
  - **Audio (`EnidPD_Crimestoppers_12_15_19.mp3`):** `POTENTIAL_TAMPERING` (broadcast audio cuts), `0` Whisper segments.
  - **Graph & PDF:** `37` nodes, `63` edges (`0` contradictions, `0` broken references); PDF `20,343` bytes (`14,653` bytes without audio).

### PROTECT
- **`PROTECT_CASE_001` (`MEVA-G423`, `11.92 s`):** `status=OK`, `12` frames sampled, **`3` `[SIMULATION]` alerts generated**.
- **`PROTECT_CASE_002` (`Avenue`, `6.09 s`):** `Avenue_test_01.avi` -> `12` frames sampled, `3` `[SIMULATION]` alerts; `Avenue_test_01_DERIVATIVE_TAMPER_blackout_demo.avi` -> `20` frames sampled, `3` `[SIMULATION]` alerts; notification channel strictly `['SIMULATION_SANDBOX']` (zero external deliveries).

---

## 9. Unavailable Evidence (Reported Honestly)

1. **`SmartHome-Bench` (`YouTube` external URLs):** Excluded per non-YouTube repository policy.
2. **`IndoorActionDataset` (`atcdatos.ugr.es`):** Host failed TLS certificate chain validation (`SSLCertVerificationError`); excluded without bypassing TLS.
3. **`fbi.gov` direct `.mp4` links:** Returned `HTTP 403` to automated HTTP requests; excluded without bypassing WAF.
4. **MuckRock FOIA & DocumentCloud police report PDFs:** MuckRock API returned `HTTP 401` (auth required) and web endpoints returned `HTTP 403`; no standalone police report PDF could be downloaded automatically (`CRIME_CASE_003` explicitly marked `NO POLICE REPORT PDF`).
5. **LAPD Newsroom (`lapdonline.org`):** Timed out / returned `HTTP 403`.

---

## 10. Unsupported Features (Cannot Be Claimed)

- `FIND` `SHOP` mode (disabled by design).
- Native `FIND` detection of `keys`, `wallet`, `spectacles`, `tablet` without opt-in proxy substitution.
- Offline scanned document OCR (`RapidOCR` not installed).
- Live physical multi-camera RTSP hardware monitoring (`NOT EXECUTED`).
- External PROTECT notifications / emergency dispatch (gated `C2`, local-only).
- `TRACE-AI CENTRAL` (unbuilt Phase 5).
- Facial recognition, person/speaker identification, audio ENF/deepfake spoofing (`D8` / `NOT_IMPLEMENTED`).

---

## 11. Known Technical Limitations

- **Uploader Format Gate:** `CRIME_CASE_001`'s original `.webm` requires the provided `.mp4` / `.wav` derivatives for Streamlit UI uploads (`VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]`).
- **Resolution Sensitivity:** `320×240` (`MultiSensor-Home1`) misses small handheld household objects; `640×360` low-light retail CCTV (`CRIME_CASE_002`) produces non-person false positives (`oven`/`tv`/`cup`).
- **Broadcast-Edited Police Releases:** Public Crime Stoppers / LAPD compilations contain title cards and multi-clip edits that trigger `T07` indicators; always pair with `CRIME_CASE_002`'s untouched `CAM_FrontLeft.mp4` (`NO_ANOMALY`) vs `TAMPER_cut_demo.mp4` (`HIGH FORENSIC CONCERN`) to show clean original-vs-tampered contrast.

---

## 12. Recommended Live Presentation Sequence

1. **FIND (`HOME_CASE_002` -> `HOME_CASE_001`):**
   - Upload `UMontreal_chute23_cam2.avi` + `HOME_CASE_002_DERIVED_REF_handbag.jpg` -> search `handbag` (shows 14 detections + crop timeline + similarity `0.658`).
   - Switch to `HOME_CASE_001` -> query `keys` to demonstrate the honest `UNSUPPORTED_CLASS` refusal (`KI-21`), then query `tv` or `book`.
2. **INVESTIGATE (`CRIME_CASE_002` -> `CRIME_CASE_001` -> `CRIME_CASE_003`):**
   - Start with **`CRIME_CASE_002`** (`CAM_FrontLeft.mp4` untouched = `NO_ANOMALY` vs `FrontLeft_TAMPER_cut_demo.mp4` via **Option C Mode 3** = `HIGH FORENSIC CONCERN`), showing both `FrontLeft` and `BackLeft` fixed CCTV angles in the Evidence Graph (`85` nodes).
   - Move to **`CRIME_CASE_001`** (`LAPD NRF022-22bb`) to demonstrate real **911 call Faster-Whisper transcription** (`19` segments referencing Paramount Drive), street surveillance tracking (`person`/`car`/`truck`), `198`-node Evidence Graph, and custody-sealed PDF report (`29.9 KB`).
   - Show **`CRIME_CASE_003`** (`Enid PD`) for clean `car` + `person` vehicle-burglary tracking (`28` detections, zero false-positive classes) and honest disclosure of broadcast edits & unavailable FOIA PDF.
3. **PROTECT (`PROTECT_CASE_001` -> `PROTECT_CASE_002`):**
   - Replay `MEVA_2018-03-10.11-55-00.12-00-00.school.G423.r13.avi` (`1920×1072`) in `RECORDED` simulation mode -> show `ZONE_INTRUSION` & `CROWD_SURGE` `[SIMULATION]` alerts and `SIMULATION_SANDBOX` local-only notification log (`C2`).
   - Replay `Avenue_train_01.avi` (normal baseline) vs `Avenue_test_01_DERIVATIVE_TAMPER_blackout_demo.avi` (`CAMERA_TAMPERING`).
