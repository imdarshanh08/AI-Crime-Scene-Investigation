# TRACE-AI Benchmark Methodology & Validation Protocol

**Effective Date:** `2026-12-04`  
**Hardware Envelope:** `Windows 11` · `AMD Ryzen 7` · `16 GB RAM` · `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)` · `Python 3.11.9` · `PyTorch 2.11.0+cu126` (`CUDA=True`)

---

## 1. Core Scientific & Forensic Rules

1. **Test-Set & Production-DB Isolation:**
   - Every benchmark and regression suite executes either strictly in read-only memory/disk mode over `datasets/realworld/` or inside isolated `%TEMP%` directories configured via `TRACE_AI_UPLOAD_DIR`, `TRACE_AI_OUTPUT_DIR`, `TRACE_AI_DATABASE_DIR`, `TRACE_AI_MASTER_DB`, `TRACE_AI_EVENTS_DB`, `TRACE_AI_CROSS_CAMERA_DB`, and `TRACE_AI_CROSS_MODAL_DB`.
   - Production SQLite databases (`database/investigation_master.db`, `find_home.db`, `find_shop.db`, `protect_live.db`) are SHA-256 verified before and after test waves and never receive benchmark or synthetic rows.
2. **GPU Workload Serialization & Honest Timing:**
   - Heavy GPU workloads (`YOLO11s`, `YOLOv8`, `RT-DETR-l`, `Blender` GLB export) run one at a time cleanly on the idle RTX 3050 (`4096 MiB` VRAM, driver spills into system RAM past ~4 GB so VRAM allocation via `torch.cuda.max_memory_allocated()` and wall latency are both logged). Audio PANNs CNN14 and Faster-Whisper `int8` run on CPU (`HF_HUB_OFFLINE=1`) per Decision `D2`.
3. **Holdout & No-Overfitting Discipline:**
   - Threshold improvements are hypothesized on error analysis subsets (e.g., `MOT16-04/10/11`, `CAVIAR`, `COCO`), then verified on untouched holdout sequences (`MOT16-02/05/09/13` for forensics, single-speaker `LibriSpeech` controls for speaker clustering) and never tuned per-clip.
4. **Evidence Taxonomy Separation:**
   - **Real-World Quantitative Validation:** Uses external ground-truth annotations (`COCO`, `VisDrone`, `MOT16`, `MOT20`, `Market-1501`, `CAVIAR`, `Wildtrack`, `LibriSpeech`, `AMI`, `FLEURS`, `ESC-50`).
   - **Controlled Manipulated Derivative Forensics:** Real public videos/images/audio edited with known splice timestamps or recompression offsets vs genuine untouched/benign controls (`T07`, `COCO ELA`, `LibriSpeech+ESC50 Audio Forensics`).
   - **Automated Functional / Unit / Blender / Browser UI Verification:** `108` `unittest` modules (`714` tests) + `24`-page live headless Chrome inspection.

---

## 2. Task-Specific Evaluation Protocols & Mathematical Metrics

### 2.1 Object Detection (`COCO 2017 val`, `VisDrone2019-DET-val`)
- **Harnesses:** [coco_belongings_det.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/coco_belongings_det.py), [visdrone_det.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/visdrone_det.py)
- **Matching:** Greedy highest-confidence descending IoU matching (`IoU >= 0.50` for `mAP@0.5` and operating points `conf=0.25`, `conf=0.35`; `IoU in 0.50:0.05:0.95` for `mAP@[0.5:0.95]`).
- **Stratification:** Overall AP, per-class AP (`person`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`), **`belongings`** subgroup (`backpack`, `handbag`, `suitcase`, `cell phone` for `FIND`), and size-tier recall (`small` area `< 32² px`, `medium` `32²–96²`, `large` `>= 96²` on VisDrone).

### 2.2 Multi-Object Tracking (`MOT16`, `MOT20`)
- **Harnesses:** [hota_track.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/hota_track.py), [mot_track.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/mot_track.py)
- **Protocol:** Evaluate `classes=[0]` (`person`), remove predictions matching MOTChallenge distractor annotations `{2, 7, 8, 12}` at `IoU >= 0.50`, score against class-1 active pedestrian GT (`conf == 1`) only.
- **Metrics:**
  - **`HOTA`** $= \frac{1}{|\mathcal{A}|}\sum_{\alpha \in 0.05..0.95} \sqrt{\text{DetA}(\alpha)\cdot\text{AssA}(\alpha)}$, decomposed into **`DetA`** and **`AssA`**.
  - **`IDF1`**, **`MOTA`**, **`IDsw`** (identity switches), **`Frag`** (track fragmentations from untracked->tracked resumes at `IoU >= 0.50`), `fps_proc`, and peak CUDA MB.

### 2.3 Cross-Camera Appearance Re-ID (`Market-1501`)
- **Harness:** [bench_reid.py](file:///c:/CrimeInvestigationAI/evaluation/bench_reid.py)
- **Protocol:** Standard single-query retrieval excluding same-camera same-ID distractors (`3,362` queries × `19,714` gallery, L2-normalized flip-averaged embeddings / Bhattacharyya histogram similarity). Metrics: **CMC Rank-1 / Rank-5 / Rank-10**, **mAP**, and **pairwise verification AP / Best-F1 / FMR**.

### 2.4 Live Surveillance Threat Heuristics (`CAVIAR CAVIARDATA1`)
- **Harness:** [caviar_protect_bench.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/caviar_protect_bench.py)
- **Protocol:** Decode real `.mpg` streams at `step=5` (`5 fps` matching `protect_engine.py` cadence). Score frame-level hits against official CVML XML `fighting`/`fighter` (`CONFRONTATION`) and `leaving object` (`ABANDONED_OBJECT`) masks, and sequence-level **`Event TP`**, **`FP Sequences`**, and **`False-Alarm Sequences / Hour`** (`total FP sequences / total sequence hours`).

### 2.5 Calibrated Multi-Camera 3D Ground-Plane Reconstruction (`Wildtrack`)
- **Harness:** [wildtrack_3d_bench.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/wildtrack_3d_bench.py)
- **Protocol:** Calibrate `TRACE-AI` planar floor homographies (`services/reconstruction/calibration.compute_homography()`) from official `C1`/`C2`/`C4` OpenCV intrinsics & extrinsics on the `Z=0` plane; project person detection foot points `((x1+x2)/2, y2)` to world `(x_m, y_m)`; fuse multi-camera projections via inverse-variance weighted clustering (`r = 0.75 m`). Score greedy Hungarian-style Euclidean world matching against Wildtrack `annotations_positions/*.json` world grid coordinates within `0.5 m` and `1.0 m` (`P`, `R`, `F1`, **`MAE_m`**, **`RMSE_m`**, and `uncertainty_covered_pct` inside `calibration.uncertainty_m`).

### 2.6 Audio Intelligence (`LibriSpeech`, `AMI SDM`, `FLEURS hi_in`, `ESC-50`)
- **Harnesses:** [asr_wer.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/asr_wer.py), [ami_diar_asr_bench.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/ami_diar_asr_bench.py), [esc50_events.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/esc50_events.py)
- **ASR:** `faster-whisper` (`tiny`, `base`, `small`, CPU `int8`, `beam_size=5`, `vad_filter=True`), normalized **`WER %`**, **`CER %`**, Language ID accuracy (`FLEURS`), and Real-Time Factor (`RTF = proc_s / audio_s`).
- **Diarization:** 10 ms frame-grid Hungarian optimal speaker-label permutation alignment computing **`Miss %`**, **`False Alarm %`**, **`Speaker Confusion %`**, and **`DER %`** (`All-Speech` and `No-Overlap`), plus predicted speaker counts (`hyp/ref`).
- **Acoustics:** Full `ESC-50` (`2,000` clips), `2 s` windows @ `1 s` hop via `PANNs CNN14` on CPU (`threshold = 0.30`): **`P`**, **`R`**, **`F1`**, **`AP`**, **`FPR`**.

### 2.7 Digital Forensics (`T07` Video, `COCO` Image ELA, `LibriSpeech+ESC50` Audio Splice)
- **Harnesses:** [tamper_lab.py](file:///c:/CrimeInvestigationAI/evaluation/tamper_lab.py), [t07_independent_audit.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/t07_independent_audit.py), [t07_supplementary_ablation.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/t07_supplementary_ablation.py), [image_forensics_bench.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/image_forensics_bench.py), [audio_forensics_bench.py](file:///c:/CrimeInvestigationAI/evaluation/realworld/audio_forensics_bench.py)
- **Protocol:** Compare unmodified originals and benign transforms (CRF 23/28, 15/24 fps, 720p scale, camera shake/whip pan, gradual dissolve, hard cut, JPEG Q80/Q85 re-save, AAC re-encode) against known manipulations (re-encoded deletions `0.5s–1.0s`, timestamp gaps, foreign insertions, freeze frames, duplicated frames/audio, local JPEG splices, silence dropouts). Metrics: **`FPR`**, **`Precision`**, **`Recall`**, **`F1`**, and **`Localisation Rate`** (`<= 1.0 s` video / `<= 0.75 s` audio of true edit).
