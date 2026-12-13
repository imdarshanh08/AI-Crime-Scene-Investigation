# TRACE-AI Demonstration Evidence Library — Source Catalog

**Root:** `demo_evidence_library/`  
**Total Footprint:** `596.26 MiB` (`625.22 MB` decimal) across `51` hashed case assets (`63` total files / `596.34 MiB` including manifests and `SOURCE_REGISTRY`; within the `500 MB – 1.5 GB` budget; non-YouTube direct repository downloads only)  
**Machine-Readable Registries:** `SHA256_MANIFEST.csv`, `DOWNLOAD_REGISTER.csv`, and per-case `manifests/case_manifest.json`

## 1. FIND — Indoor Home-Camera Cases

| Case ID | Source Dataset | Source Category | Direct Source URL(s) | Retained Files |
|---|---|---|---|---|
| **`HOME_CASE_001`** | **MultiSensor-Home1** (Nagoya University, `thanhhff/MultiSensor-Home1`) | `RESEARCH DATASET RECORDING` | `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/resolve/main/MultiSensor-Home1.zip` (HTTP Range extracted), `Home1-Layout.png`, `all_labels.json` | 6 multi-view `.mp4` clips (`320×240`, `29.97 fps`), layout diagram, labels JSON, 2 derived reference crops (`tv`, `couch`) |
| **`HOME_CASE_002`** | **Multiple Cameras Fall Dataset** (`chute23`, Université de Montréal DIRO) | `RESEARCH DATASET RECORDING` | `https://www.iro.umontreal.ca/~labimage/Dataset/chute-zip/chute23.zip` (HTTP Range extracted), `technicalReport.pdf` | 2 living-room `.avi` clips (`720×480`, `120 fps`, normal daily activity scenario `chute23`), technical report PDF, 3 derived reference crops (`suitcase`, `handbag`, `chair`) |

## 2. INVESTIGATE — Real Documented Criminal Cases

| Case ID | Documented Incident & Agency | Source Category | Direct Source URL(s) | Retained Files & Attribution Notes |
|---|---|---|---|---|
| **`CRIME_CASE_001`** | **LAPD Critical Incident NRF022-22bb** — Hollywood Residential Burglary & Foot Pursuit (June 8, 2022, suspect Anthony Huapaya) | `REAL-WORLD CAMERA RECORDING` | `https://upload.wikimedia.org/wikipedia/commons/7/7f/Armed_burglar_shot_being_chased_by_LAPD_in_Hollywood_streets_%288_June_2022%29.webm` (`Category:PD_LAPD`) | Untouched original `.webm` (`1920×1080`, `363.32 s`) + clearly labelled segment derivatives (911 call `.wav`, surveillance `.mp4`, bodycam1 `.mp4`, tamper-cut `.mp4`), 2 derived stills, official summary. Standalone LAPD PDF unavailable (`lapdonline.org` timed out / HTTP 403). |
| **`CRIME_CASE_002`** | **Hollywood FL Police Dept. — T-Mobile Smash-and-Grab Burglary** (May 20, 2018, 4907 Sheridan St, Hollywood, FL) | `REAL-WORLD CAMERA RECORDING` | `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left.mp4` & `...Back_Left.mp4` & `...Front_Left.mp3` | 2 untouched fixed CCTV camera angles (`FrontLeft` `80.81 s`, `BackLeft` `77.74 s`, `640×360 @ 15 fps`), appeal `.mp3` + `.wav` derivative, 1 controlled tamper-cut derivative, 2 derived stills, appeal summary. No separate court/police PDF available. |
| **`CRIME_CASE_003`** | **City of Enid Police Dept. — Brookside Car Burglaries** (Dec 13, 2019, Enid, OK) | `REAL-WORLD CAMERA RECORDING` | `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.mp4`, `.mp3`, `.png` | Untouched `.mp4` (`854×480`, `59.82 s`), `.mp3` (`59.81 s`), `.png`, `.wav` derivative, appeal summary. MuckRock FOIA API required login (`401`) and DocumentCloud/MuckRock HTML returned `403`; no separate police report PDF available. |

## 3. PROTECT — Fixed Outdoor / Entrance / Perimeter Surveillance

| Case ID | Source Dataset | Source Category | Direct Source URL(s) | Retained Files |
|---|---|---|---|---|
| **`PROTECT_CASE_001`** | **MEVA** (Kitware / IARPA, `mevadata-public-01`) | `RESEARCH DATASET RECORDING` | `https://mevadata-public-01.s3.amazonaws.com/drop-4-hadcv22/2018-03-10/12/2018-03-10.11-55-00.12-00-00.school.G423.r13.avi` & `...G424.r13.avi`, `http://mevadata.org/resources/MEVA-data-license.txt` | 2 synchronized fixed outdoor entrance/perimeter `.avi` streams (`1920×1072` & `1920×1080`, `30 fps`, `~300 s` each), licence text, zone configuration JSON. |
| **`PROTECT_CASE_002`** | **CUHK Avenue Dataset** (CUHK Multimedia Lab) | `RESEARCH DATASET RECORDING` | `https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip` (HTTP Range extracted), `ground_truth_demo.zip` | 1 normal baseline `.avi` (`train_01`) + 3 anomaly `.avi` sequences (`test_01/02/03`, `640×360 @ 25 fps`), GT zip, 1 controlled blackout tampering derivative (`Avenue_test_01_DERIVATIVE_TAMPER_blackout_demo.avi`), zone configuration JSON. |
