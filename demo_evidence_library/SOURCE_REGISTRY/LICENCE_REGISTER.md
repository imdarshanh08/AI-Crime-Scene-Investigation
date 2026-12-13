# TRACE-AI Demonstration Evidence Library — Licence & Usage Register

| Source / Dataset | Cases | Licence / Legal Status | Attribution & Usage Obligations | Restrictions / Notes |
|---|---|---|---|---|
| **MultiSensor-Home1** (`thanhhff/MultiSensor-Home1`) | `HOME_CASE_001` | **CC BY 4.0** (verified in HF repo `README.md`) | Cite Nguyen et al., *"MultiSensor-Home: A Wide-area Multi-modal Multi-view Dataset for Action Recognition and Transformer-based Sensor Fusion"* (IEEE FG 2025). | Attribution required. |
| **Multiple Cameras Fall Dataset** (Univ. of Montréal DIRO) | `HOME_CASE_002` | **Academic / Research Use** (free download for academic research) | Cite Auvinet et al., *"Multiple cameras fall dataset"*, Technical Report 1350, DIRO — Université de Montréal, July 2010. | Academic/research evaluation only. |
| **LAPD Critical Incident Release** (`NRF022-22bb` via Wikimedia Commons `Category:PD_LAPD`) | `CRIME_CASE_001` | **Public Domain (`PD LAPD`)** | California local government agency public record; credit Los Angeles Police Department (LAPD). | Publicly circulated compilation (not raw unredacted master); derivatives clearly labelled. |
| **Hollywood FL PD / HCTV Crime Stoppers** (`hctvfl-*` via Internet Archive) | `CRIME_CASE_002` | **Public Municipal Police Appeal** | Attribute Hollywood Police Department (FL) / Hollywood Community Television via Internet Archive. | Public appeal broadcast copy; non-commercial academic demonstration use. |
| **City of Enid Police Dept. Crime Stoppers** (`enidok-Crimestoppers_12_15_19` via Internet Archive) | `CRIME_CASE_003` | **Public Municipal Police Appeal** | Attribute City of Enid Police Department (OK) / Crime Stoppers via Internet Archive. | Public appeal broadcast copy; non-commercial academic demonstration use. |
| **MEVA** (`mevadata-public-01` S3 Open Data) | `PROTECT_CASE_001` | **CC BY 4.0** (`MEVA-data-license.txt` retained locally) | Credit Kitware Inc. and IARPA MEVA/DIVA program; indicate if changes are made. | Permissive with attribution. |
| **CUHK Avenue Dataset** | `PROTECT_CASE_002` | **Academic / Non-Commercial Research** | Credit Multimedia Lab, Chinese University of Hong Kong (Lu et al., ICCV 2013). | Non-commercial research & education only. |

## Unavailable / Excluded Sources (Documented Honestly)
1. **SmartHome-Bench external YouTube URLs:** Excluded per collection policy (non-YouTube direct repository downloads only).
2. **`IndoorActionDataset` (`atcdatos.ugr.es`):** Excluded because the host failed TLS certificate chain verification in Python (`SSLCertVerificationError`); no SSL bypass performed.
3. **`fbi.gov` direct `.mp4` links:** Returned `HTTP 403` to automated HTTP clients; excluded rather than bypassing WAF checks.
4. **MuckRock FOIA & DocumentCloud APIs:** MuckRock API returned `HTTP 401` (auth required) and DocumentCloud/MuckRock web pages returned `HTTP 403`; standalone police report PDFs were therefore unavailable via automated download and are not fabricated.
5. **LAPD Newsroom (`lapdonline.org`):** Timed out / returned `HTTP 403`; public-record text summary was sourced from Wikimedia Commons `PD LAPD` metadata.
