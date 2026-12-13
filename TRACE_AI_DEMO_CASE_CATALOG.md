# TRACE-AI Demonstration Case Catalog

**Root Directory:** `D:\CrimeInvestigationAI\demo_evidence_library\`  
**Total Size:** `625.22 MB` across `51` files (`SOURCE_REGISTRY/SHA256_MANIFEST.csv`)  
**Collection Policy:** Non-YouTube direct repository downloads only; originals preserved untouched; controlled derivatives stored separately with SHA-256 provenance.

---

## Case Summary Index

| Domain | Case ID | Title & Source | Category | Files | Demonstrated Features |
|---|---|---|---|---:|---|
| **FIND** | `HOME_CASE_001` | Multi-View Smart Home (`MultiSensor-Home1`) | `RESEARCH DATASET RECORDING` | 10 | `HOME` search (`book`, `tv`), HSV ref similarity, `KI-21` `keys` refusal |
| **FIND** | `HOME_CASE_002` | Living Room Multi-Camera (`UMontreal chute23`) | `RESEARCH DATASET RECORDING` | 6 | `HOME` search (`suitcase`, `handbag`), ref crop matching |
| **INVESTIGATE** | `CRIME_CASE_001` | LAPD NRF022-22bb Hollywood Burglary & Pursuit (2022) | `REAL-WORLD CAMERA RECORDING` | 9 | CCTV + bodycam tracking, 911 Whisper ASR, Option C Mode 3, 198-node graph, PDF |
| **INVESTIGATE** | `CRIME_CASE_002` | Hollywood FL PD T-Mobile Smash-and-Grab Burglary (2018) | `REAL-WORLD CAMERA RECORDING` | 9 | 2-angle fixed CCTV, clean `NO_ANOMALY` vs Option C Mode 3 cut detection, 85-node graph, PDF |
| **INVESTIGATE** | `CRIME_CASE_003` | City of Enid PD Brookside Car Burglaries (2019) | `REAL-WORLD CAMERA RECORDING` | 6 | Vehicle/person burglary tracking, 37-node graph, PDF, honest FOIA-gap disclosure |
| **PROTECT** | `PROTECT_CASE_001` | MEVA School Entrance & Perimeter (`G423`, `G424`) | `RESEARCH DATASET RECORDING` | 4 | `ZONE_INTRUSION`, `CROWD_SURGE`, `RECORDED` simulation alerts (`SIMULATION_SANDBOX`) |
| **PROTECT** | `PROTECT_CASE_002` | CUHK Avenue Building Walkway & Tamper Demo | `RESEARCH DATASET RECORDING` | 7 | Normal vs anomaly comparison, `ZONE_INTRUSION`, `CAMERA_TAMPERING` blackout alert |

---

## Complete File-by-File Inventory (`51` Assets)

### 1. FIND / `HOME_CASE_001` (`CC BY 4.0` — Nagoya University `thanhhff/MultiSensor-Home1`)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source URL |
|---|---|---|---:|---|---|
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_00-View1-Part2.mp4` | Original | `.mp4` (`320×240`) | `794,441` | `677c49796277aae8471511361475d42e462004be3a0f036362495f474925c821` | `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/resolve/main/MultiSensor-Home1.zip#01/00-View1-Part2.mp4` |
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_00-View2-Part2.mp4` | Original | `.mp4` (`320×240`) | `840,437` | `1d9e592e30cbf25a5d367ec369073e71483fa67c27f14fa403c02a5cbd42f27f` | `...#01/00-View2-Part2.mp4` |
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_03-View1-Part1.mp4` | Original | `.mp4` (`320×240`) | `1,437,323` | `6a7d520146fcd245ebe143ad77acc5b61b323f9083dcf854913a00036a66b0b2` | `...#01/03-View1-Part1.mp4` |
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_03-View2-Part1.mp4` | Original | `.mp4` (`320×240`) | `1,484,422` | `d1a502e97d00a3648d64877eb04bc63b314d89fe3bc2ebd1908ec53fb85c28d1` | `...#01/03-View2-Part1.mp4` |
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_03-View3-Part1.mp4` | Original | `.mp4` (`320×240`) | `1,588,782` | `1cdf2ef3a25fddaf85d74899e2b9f7bbe54a361fba6c691836cfc0b730711ec2` | `...#01/03-View3-Part1.mp4` |
| `FIND/HOME_CASE_001/original_videos/MSHome1_01_16-View1-Part1.mp4` | Original | `.mp4` (`320×240`) | `926,424` | `03dd35fa536cb1251a8bf5265dce8861968ba013948492c70deb266a74e69feb` | `...#01/16-View1-Part1.mp4` |
| `FIND/HOME_CASE_001/metadata/Home1-Layout.png` | Original | `.png` | `497,305` | `6e0bbc1e7282b22829346334fdf1e691d0f3fee12fc791d7083f6aed5369ec71` | `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/resolve/main/Home1-Layout.png` |
| `FIND/HOME_CASE_001/metadata/all_labels.json` | Metadata | `.json` | `340,384` | `789c7ba6a9ec1a79a5b7fa33ac8aebfdbba440679bb8f2dbe73958badd741910` | `https://huggingface.co/datasets/thanhhff/MultiSensor-Home1/raw/main/all_labels.json` |
| `FIND/HOME_CASE_001/reference_images/HOME_CASE_001_DERIVED_REF_couch.jpg` | Derived Crop | `.jpg` | `4,377` | `b631fdcd62b330498ee44f0728f4186fc1e20bdc46d1bdedee50c7f893de971b` | Derived from `MSHome1_01_16-View1-Part1.mp4` frame 901 |
| `FIND/HOME_CASE_001/reference_images/HOME_CASE_001_DERIVED_REF_tv.jpg` | Derived Crop | `.jpg` | `1,122` | `d566b691c95914c6fa798918bb2c3826b593711203a7c68fe52bbf54a11c2990` | Derived from `MSHome1_01_16-View1-Part1.mp4` frame 322 |

### 2. FIND / `HOME_CASE_002` (`Academic / Research Use` — Université de Montréal DIRO `chute23`)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source URL |
|---|---|---|---:|---|---|
| `FIND/HOME_CASE_002/original_videos/UMontreal_chute23_cam1.avi` | Original | `.avi` (`720×480`) | `95,766,862` | `6e281375eebfdd35052883a1d69f401ecd879141f049fdd6c84a50cf6e69c6ed` | `https://www.iro.umontreal.ca/~labimage/Dataset/chute-zip/chute23.zip#chute23/cam1.avi` |
| `FIND/HOME_CASE_002/original_videos/UMontreal_chute23_cam2.avi` | Original | `.avi` (`720×480`) | `62,389,094` | `d43588d69fe96ea35aef8b45771ed3ce498b958f4fc3956903bee3d25a8225fa` | `https://www.iro.umontreal.ca/~labimage/Dataset/chute-zip/chute23.zip#chute23/cam2.avi` |
| `FIND/HOME_CASE_002/metadata/technicalReport.pdf` | Metadata | `.pdf` | `3,614,722` | `9b1c06951baba1045a7126d42d6a472a1ac318c62c4efd6e42730f46376771aa` | `https://www.iro.umontreal.ca/~labimage/Dataset/technicalReport.pdf` |
| `FIND/HOME_CASE_002/reference_images/HOME_CASE_002_DERIVED_REF_chair.jpg` | Derived Crop | `.jpg` | `7,571` | `e2fab99267a7a2785da0e3c0b030981e136e13d730e32a539f76f879281c8e53` | Derived from `cam2.avi` frame 2160 |
| `FIND/HOME_CASE_002/reference_images/HOME_CASE_002_DERIVED_REF_handbag.jpg` | Derived Crop | `.jpg` | `2,457` | `4a1758ea30f17e41f6fdfe8483888762e34c598e30ff328dc72550d5bdd7bfe8` | Derived from `cam2.avi` frame 540 |
| `FIND/HOME_CASE_002/reference_images/HOME_CASE_002_DERIVED_REF_suitcase.jpg` | Derived Crop | `.jpg` | `6,681` | `78cc50e33e0125ad68778a90370d88e55b7ab6b43bd8b8fa69044d17ff06951f` | Derived from `cam2.avi` frame 1350 |

### 3. INVESTIGATE / `CRIME_CASE_001` (`Public Domain PD LAPD` — LAPD NRF022-22bb)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source / Provenance |
|---|---|---|---:|---|---|
| `INVESTIGATE/CRIME_CASE_001/original_videos/Armed_burglar_shot_being_chased_by_LAPD_in_Hollywood_streets_(8_June_2022).webm` | Original | `.webm` (`1920×1080`) | `77,189,971` | `59bc410a4fab4e45305eee71b8802652ab21890161416504527f38cb6d9fa599` | `https://upload.wikimedia.org/wikipedia/commons/7/7f/Armed_burglar_shot_being_chased_by_LAPD_in_Hollywood_streets_%288_June_2022%29.webm` |
| `INVESTIGATE/CRIME_CASE_001/audio/CRIME_CASE_001_DERIVATIVE_911_call_0m00s_1m28s.wav` | Derivative | `.wav` (`16 kHz`) | `2,816,478` | `db0b6a5197a8b2c8e181b998512c11b3747f150f9fd6283ea7a74d11946edc1b` | Extracted `0:00–1:28` from original `.webm` |
| `INVESTIGATE/CRIME_CASE_001/derivatives/CRIME_CASE_001_DERIVATIVE_surveillance_1m28s_3m18s.mp4` | Derivative | `.mp4` (`1920×1080`) | `14,910,519` | `78e1f4ec9d900a8ae7dee634084fe019a7e8dd69c5c5c9f62057df52898425ac` | Extracted `1:28–3:18` from original `.webm` |
| `INVESTIGATE/CRIME_CASE_001/derivatives/CRIME_CASE_001_DERIVATIVE_bodycam1_3m18s_4m44s.mp4` | Derivative | `.mp4` (`1920×1080`) | `85,645,936` | `84a9c5708b591b8f72882febe6dc6adda234199ce54ea84bb20725aa7deaf896` | Extracted `3:18–4:44` from original `.webm` |
| `INVESTIGATE/CRIME_CASE_001/derivatives/CRIME_CASE_001_DERIVATIVE_surveillance_TAMPER_cut_demo.mp4` | Controlled Tamper | `.mp4` (`1920×1080`) | `18,797,812` | `0f5eacd12f437c5fc520d29c193c7fe27f14b68e9843b93ad2334f9ccdb5b39a` | `25.0–29.0 s` removed from `surveillance_1m28s_3m18s.mp4` |
| `INVESTIGATE/CRIME_CASE_001/photographs/CRIME_CASE_001_DERIVED_STILL_surveillance_t15s.jpg` | Derived Still | `.jpg` | `237,885` | `918a311f6f636e9cef3eaae758582f42137506c330c3ca2e0b5f6e42bee49e6c` | Frame at `15.0 s` of surveillance derivative |
| `INVESTIGATE/CRIME_CASE_001/photographs/CRIME_CASE_001_DERIVED_STILL_bodycam1_t10s.jpg` | Derived Still | `.jpg` | `387,371` | `5f7e855036977fde69c0cb5a4c4c197525a2ae85102e2d71aa3519c31138ee87` | Frame at `10.0 s` of bodycam1 derivative |
| `INVESTIGATE/CRIME_CASE_001/case_context/INCIDENT_SUMMARY.md` | Context | `.md` | `1,966` | `e789d852a9966ef3050905bc0fc6e7387343b509f93301a775e3d104b3b167de` | Factual summary from LAPD/Wikimedia record |
| `INVESTIGATE/CRIME_CASE_001/documents/LAPD_NRF022_22bb_Public_Record_Summary.txt` | Context Doc | `.txt` | `642` | `b6e2261eb71b066fb56cb71ae6409ed745bfa2bf1d13f66a9930516de78d8a0f` | Text summary of LAPD release |

### 4. INVESTIGATE / `CRIME_CASE_002` (`Public Municipal Police Appeal` — Hollywood FL PD)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source / Provenance |
|---|---|---|---:|---|---|
| `INVESTIGATE/CRIME_CASE_002/original_videos/HollywoodFLPD_TMobile_Burglary_CAM_FrontLeft.mp4` | Original | `.mp4` (`640×360`) | `8,333,043` | `48d7de31b42842587a2654257cea59e8ac6fc68c40925006db7b86f326c63f78` | `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left.mp4` |
| `INVESTIGATE/CRIME_CASE_002/original_videos/HollywoodFLPD_TMobile_Burglary_CAM_BackLeft.mp4` | Original | `.mp4` (`640×360`) | `6,833,341` | `301c31155957fd2b914d74fbc5224ecf7089c5f946ab1ad49fb1e97485239d8f` | `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_Back_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_Back_Left.mp4` |
| `INVESTIGATE/CRIME_CASE_002/audio/HollywoodFLPD_TMobile_Burglary_CAM_FrontLeft.mp3` | Original | `.mp3` | `972,644` | `432c455e12e2f41adc3a0af2805611d0f53cd66eacd946e698ca19cc403fd202` | `https://archive.org/download/hctvfl-Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left/Surveillance_Video_-_Suspects_Smash_Through_T-Mobile_Store_-_Front_Left.mp3` |
| `INVESTIGATE/CRIME_CASE_002/audio/CRIME_CASE_002_DERIVATIVE_FrontLeft_16k.wav` | Derivative | `.wav` | `2,585,820` | `246be8fd42c0d9a89d3cda4e488306840de2268df12d7262565d5c128d7d9060` | Resampled 16 kHz WAV from `.mp3` |
| `INVESTIGATE/CRIME_CASE_002/derivatives/CRIME_CASE_002_DERIVATIVE_FrontLeft_TAMPER_cut_demo.mp4` | Controlled Tamper | `.mp4` | `2,786,925` | `c5c98e54ee366cbe2e7592f963b7c355ae938b71a0ed4a37bf711c2d2f2c2c8f` | `20.0–24.0 s` removed from `CAM_FrontLeft.mp4` |
| `INVESTIGATE/CRIME_CASE_002/photographs/CRIME_CASE_002_DERIVED_STILL_FrontLeft_t15s.jpg` | Derived Still | `.jpg` | `79,540` | `95aaf6804948ce97ae0f9a61aeeb4cf387d8a55e2ee8ed0c7374403e38cd1736` | Still at `15.0 s` (`FrontLeft`) |
| `INVESTIGATE/CRIME_CASE_002/photographs/CRIME_CASE_002_DERIVED_STILL_BackLeft_t15s.jpg` | Derived Still | `.jpg` | `88,070` | `d94749231982cac93b83976341bac645a7b2d28564a5de8de0219b8c45603386` | Still at `15.0 s` (`BackLeft`) |
| `INVESTIGATE/CRIME_CASE_002/case_context/INCIDENT_SUMMARY.md` | Context | `.md` | `1,452` | `a31dc510b4608823dedb7959d1ff2668eab6b2f256e0ce5597b1d9a9da3ad3aa` | Factual summary from Hollywood PD appeal |
| `INVESTIGATE/CRIME_CASE_002/documents/HollywoodFLPD_TMobile_Appeal_Summary.txt` | Context Doc | `.txt` | `428` | `371559f5140a9acb4ba9afe3409f4c8af059980c053495727c75a330d15fbccc` | Text summary of appeal |

### 5. INVESTIGATE / `CRIME_CASE_003` (`Public Municipal Police Appeal` — City of Enid PD)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source / Provenance |
|---|---|---|---:|---|---|
| `INVESTIGATE/CRIME_CASE_003/original_videos/EnidPD_Crimestoppers_12_15_19.mp4` | Original | `.mp4` (`854×480`) | `5,879,518` | `6e7ae9d1e2bbff43aa37d6040f9b8943eb53b5090824f2ff31c44d7ffb43a869` | `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.mp4` |
| `INVESTIGATE/CRIME_CASE_003/audio/EnidPD_Crimestoppers_12_15_19.mp3` | Original | `.mp3` | `720,313` | `14a33dc432d264290a4a20491512af21820994d9b4316ab5e07a59aba18c6d08` | `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.mp3` |
| `INVESTIGATE/CRIME_CASE_003/audio/CRIME_CASE_003_DERIVATIVE_16k.wav` | Derivative | `.wav` | `1,914,112` | `5854026689822bec8c3d93745bd74a656d57dae60e8e7c3438f95ddbb3df7364` | Resampled 16 kHz WAV from `.mp3` |
| `INVESTIGATE/CRIME_CASE_003/photographs/EnidPD_Crimestoppers_12_15_19.png` | Original | `.png` | `40,807` | `6cc2ccfcebcb588705823231acd47697c3cf2d23e75c01d6e43c23991519dcc6` | `https://archive.org/download/enidok-Crimestoppers_12_15_19/Crimestoppers_12_15_19.png` |
| `INVESTIGATE/CRIME_CASE_003/case_context/INCIDENT_SUMMARY.md` | Context | `.md` | `1,092` | `ca73aff35059720170c2ef205c981aa3427adc0dbc1302365e1ab080d72b3e73` | Summary & FOIA unavailability note |
| `INVESTIGATE/CRIME_CASE_003/documents/EnidPD_Crimestoppers_Appeal_Summary.txt` | Context Doc | `.txt` | `420` | `bb2b062fefeb1f0e4d8ca09f846d3bf57bc0dcca935515271b2490e2074d7aaa` | Text summary of appeal |

### 6. PROTECT / `PROTECT_CASE_001` (`CC BY 4.0` — Kitware / IARPA MEVA)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source URL |
|---|---|---|---:|---|---|
| `PROTECT/PROTECT_CASE_001/camera_01/MEVA_2018-03-10.11-55-00.12-00-00.school.G423.r13.avi` | Original | `.avi` (`1920×1072`) | `74,454,326` | `c430c181f5607b40e8f6f2388be4011f99efb2536e902af16476e51c37e335a5` | `https://mevadata-public-01.s3.amazonaws.com/drop-4-hadcv22/2018-03-10/12/2018-03-10.11-55-00.12-00-00.school.G423.r13.avi` |
| `PROTECT/PROTECT_CASE_001/camera_02/MEVA_2018-03-10.11-55-07.12-00-07.school.G424.r13.avi` | Original | `.avi` (`1920×1080`) | `90,686,820` | `50c0df9d4c598e812265991ca1d1108a1a283f402ecb530f0c9138a0f45baf5a` | `https://mevadata-public-01.s3.amazonaws.com/drop-4-hadcv22/2018-03-10/12/2018-03-10.11-55-07.12-00-07.school.G424.r13.avi` |
| `PROTECT/PROTECT_CASE_001/metadata/MEVA-data-license.txt` | Licence | `.txt` | `19,055` | `bdeedfb765049c87f92a2450369ad70882fca3371190b2a6b7e560e103c922e8` | `http://mevadata.org/resources/MEVA-data-license.txt` |
| `PROTECT/PROTECT_CASE_001/zone_scenarios/PROTECT_CASE_001_zones.json` | Config | `.json` | `1,929` | `c0ba82ce9a416db3761d58a944626afbbd1981feb742696ea594977b58a7cd90` | Local zone/rule scenario definition |

### 7. PROTECT / `PROTECT_CASE_002` (`Academic / Non-Commercial` — CUHK Avenue)
| Relative Path | Role | Format | Size (bytes) | SHA-256 | Source / Provenance |
|---|---|---|---:|---|---|
| `PROTECT/PROTECT_CASE_002/camera_01/Avenue_train_01.avi` | Original | `.avi` (`640×360`) | `14,408,870` | `46830f121861aebe9096c7e9f1ba3f7e771eb41fd5d1af2f405a3da3e677d01b` | `https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip#Avenue Dataset/training_videos/01.avi` |
| `PROTECT/PROTECT_CASE_002/camera_02/Avenue_test_01.avi` | Original | `.avi` (`640×360`) | `15,842,016` | `d0b954843725d363944d4a934f7d032d4210f6e9d890d43032d04309e591d720` | `...#Avenue Dataset/testing_videos/01.avi` |
| `PROTECT/PROTECT_CASE_002/camera_02/Avenue_test_02.avi` | Original | `.avi` (`640×360`) | `12,105,444` | `a1ebd293079bd0bf59b62c85ef5c7a19853a45fe4e1d46661806a433a88c502c` | `...#Avenue Dataset/testing_videos/02.avi` |
| `PROTECT/PROTECT_CASE_002/camera_02/Avenue_test_03.avi` | Original | `.avi` (`640×360`) | `8,368,256` | `8763ec69e6ae5a2ca205fb4bbf3487e446352bdef9d63ab3b7c1626a7d5d3299` | `...#Avenue Dataset/testing_videos/03.avi` |
| `PROTECT/PROTECT_CASE_002/metadata/Avenue_ground_truth_demo.zip` | Metadata | `.zip` | `931,269` | `60fec1728ec8f73a58aad3aeb5729d70a805a47e0b8eb4bf91ab67ef06386d77` | `https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip` |
| `PROTECT/PROTECT_CASE_002/zone_scenarios/Avenue_test_01_DERIVATIVE_TAMPER_blackout_demo.avi` | Controlled Tamper | `.avi` (`640×360`) | `8,475,340` | `92f2ac4a38ecf8eacaee2b1f6d59004bcf9d52ff70cad8a2741ab761d43b4beb` | `15.0–20.0 s` darkened in `Avenue_test_01.avi` |
| `PROTECT/PROTECT_CASE_002/zone_scenarios/PROTECT_CASE_002_zones.json` | Config | `.json` | `1,407` | `e7d8f33f914ac15b61743e5fe17888168846590e9c23fd3d9656a8abe8551551` | Local zone/rule scenario definition |
