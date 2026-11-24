# 🔍 AI Crime Scene & CCTV Investigation Assistant (TRACE-AI)
**Multimodal AI for Evidence Linking and Incident Reconstruction**

---

## 🚀 Quick Start (Windows 11)

### 1. Launch the Application
Open PowerShell in `C:\CrimeInvestigationAI` and run:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open your browser to: **`http://localhost:8501`**

---

## 🛠️ System Architecture & Hardware Optimization

- **Host Machine**: ASUS TUF A15 (AMD Ryzen 7, 16 GB RAM, Windows 11)
- **GPU Acceleration**: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- **Computer Vision Pipeline**: YOLOv8 Nano (`yolov8n.pt`) with ByteTrack tracking
  - Memory-safe inference with periodic `torch.cuda.empty_cache()`
  - Native **H.264 (yuv420p)** encoding via PyAV for instant HTML5 browser playback
- **Audio Intelligence Pipeline**: Faster-Whisper (`base` model) on CPU `int8`
  - Preserves 100% of GPU VRAM exclusively for vision tasks
  - Native PyAV extraction of audio tracks from CCTV video containers
- **Persistence Layer**: SQLite WAL (`database/investigation_master.db`)
  - Survives application restarts, browser reloads, and system reboots
- **Knowledge Graph**: NetworkX + PyVis interactive HTML visualization
- **Reporting Engine**: ReportLab forensic PDF dossier generator

---

## 📑 The 13 Forensic Workflow Sections

| # | Section / Tab | Functionality |
|---|---|---|
| **0** | **🎬 TRACE-AI Workstation** | **Dual-Pane Live Investigation Dashboard**: 2×2 Multi-Camera CCTV Grid on the left + Live Interactive Evidence Graph, Incident Flow, and Verification Action Bar (`[CONFIRMED] [NEEDS REVIEW] [INCORRECT]`) on the right. |
| **1** | **📊 Dashboard** | Case metrics overview, digital chain of custody with SHA-256 integrity hashes, modality breakdown, investigator audit logs, and **Live Cryptographic Evidence Integrity Audit Tool** (recomputes streaming SHA-256 directly from disk to detect tampering or bit rot). |
| **2** | **📹 CCTV Upload** | Multi-video streaming upload (MP4, AVI, MOV, MKV), OpenCV metadata extraction (duration, FPS, resolution), unique Camera ID assignment (`CAM-01`, `CAM-02`), and thumbnail generation. |
| **3** | **🤖 Video Detection** | YOLOv8 + ByteTrack multi-object tracking, confidence/interval sliders, class filters, interactive H.264 annotated video playback, and keyframe snapshots. |
| **4** | **📷 Photo Evidence** | Crime scene photograph upload, object/evidence detection, and annotated visual evidence archives. |
| **5** | **🎙️ Audio Intelligence** | Dual-input audio engine: extracts audio from CCTV recordings or accepts standalone 911/dispatch recordings. Generates timestamped original transcripts and English translations. |
| **6** | **🗄️ Evidence Repository** | Consolidated, filterable database of all observations across all modalities with CSV export. |
| **7** | **⏱️ Event Reconstruction** | **Dual Subtabs**: (1) Candidate Event Generator grouping consecutive sightings by time proximity and tracking IDs; (2) **Unified Chronological Evidence Timeline** with linked image snapshots and audio playback. |
| **8** | **🌐 Cross-Camera Linking** | **Triple Subtabs**: (1) Cross-Camera Sighting Correlation with camera time anchors; (2) **Audio-Visual Cross-Modal Correlation** linking speech keywords to visual object sightings; (3) **Side-by-Side CCTV Sighting Comparison & Forensic Linker** (renders zoomed subject crops, full context frames, Δt transit time calculation, and one-click knowledge graph relationship recording). |
| **9** | **🕸️ Evidence Graph** | **Advanced Multimodal Knowledge Graph** featuring: (1) Circular nodes embedding actual detection crop photographs; (2) Live floating glassmorphism forensic HUD inspector; (3) 3 Layout Perspectives (Force-Directed, Left-to-Right Timeline, Hierarchy Tree); (4) Spatio-temporal transit trajectories with $\Delta t$; (5) Real-time integration of investigator-confirmed links from the database; (6) NetworkX Centrality Analytics (Key Evidence Hub & Critical Bridge); (7) Standalone HTML and GraphML exports. |
| **10** | **🔍 Investigation Search** | Natural language and keyword search engine supporting queries like *"Show all detections from CAM-03"* or *"Find speech mentioning backpack"*. |
| **11** | **🧑‍⚖️ Verification Centre** | Dedicated human-in-the-loop review workstation for approving, rejecting, or flagging AI findings with immutable audit logging and **Formal Audit Trail CSV Export**. |
| **12** | **📄 Reports & Export** | Generates formal, publication-ready Forensic Investigation PDF Dossiers with **Section 3: CCTV Video Analytical Summaries & Incident Activity Synopses**, chain of custody hashes, observations table, event timeline, and legal disclaimers. |

---

## 🎯 Review & Demonstration Walkthrough

When presenting this project to an evaluator or review panel:

1. **Step 1: Open Tab 0 (`🎬 TRACE-AI Workstation`)**
   - Highlight the split-screen design matching real-world police command centers.
   - Point out the **Multi-Camera Matrix** on the left with camera feeds and target tracking tags.
   - Show the **Live Evidence Graph** on the right with circular image nodes and the **Chronological Incident Flow** list underneath.
   - Demonstrate clicking **`[✅ CONFIRMED]`** on an observation to show instant human-in-the-loop verification.

2. **Step 2: Open Tab 1 (`📊 Dashboard`)**
   - Click **`🔐 Run Cryptographic Evidence Integrity Audit`**.
   - Show the live streaming SHA-256 calculation across all files on disk, verifying 100% hash consistency with legal chain of custody requirements.

3. **Step 3: Open Tab 8 (`🌐 Cross-Camera Linking`) -> Subtab 3 (`👥 Side-by-Side Sighting Comparison`)**
   - Select Sighting A from Camera 1 and Sighting B from Camera 2.
   - Show the simultaneous rendering of the zoomed subject crop and full frame context.
   - Point out the automatic $\Delta t$ calculation (e.g. $+12.50\text{s}$ transit time) and transit plausibility check.
   - Click **`💾 Record Forensic Link in Knowledge Graph`** to establish a formal correlation.

4. **Step 4: Open Tab 9 (`🕸️ Evidence Graph`)**
   - Hover or click on the linked sightings to display the glassmorphism HUD card with detection details.
   - Switch layout to **Timeline (Left-to-Right)** to display chronological sequence.
   - Show the investigator-confirmed relationship line dynamically rendered in emerald green.
   - Click **Download Interactive HTML Graph** for court-ready offline evidence inspection.

5. **Step 5: Open Tab 10 (`🔍 Investigation Search`)**
   - Type: `"Show all detections from CAM-05"` or `"backpack"` to demonstrate intent parsing, camera filtering, and evidence retrieval.

6. **Step 6: Open Tab 11 (`🧑‍⚖️ Verification Centre`)**
   - Show the interactive table editor for human-in-the-loop approval, rejection, and investigator notes.
   - Click **`📥 Download Formal Forensic Audit Trail (CSV)`** to export the timestamped chain of custody.

7. **Step 7: Open Tab 12 (`📄 Reports & Export`)**
   - Enter your case reference number and click **Generate Forensic PDF Report**.
   - Download and open the generated PDF to show the formal chain of custody, SHA-256 hashes, verified evidence register, and **CCTV Video Analytical Summaries**.

---

## 🔬 Measured Performance Benchmarks (Empirical Ground Truth)

The system includes an automated evaluation benchmark (`python -m evaluation.scenario`) that scores tracking, cross-camera Re-ID, knowledge graph integrity, and incident reconstruction against human-annotated ground truth.

| Evaluation Dimension | Metric | Measured Result | Benchmark Standard | Forensic Significance |
|---|---|---|---|---|
| **Tracking Quality** | False Track Rate | **0.00%** (0 / 6) | < 5.0% | Zero phantom trajectories or noise tracks |
| **Tracking Coverage** | Appearance Recall | **100.0%** (6 / 6) | > 90.0% | Every ground-truth target appearance tracked |
| **Re-ID Association** | Re-ID Precision (Strong) | **100.0%** (1.00) | > 85.0% | Zero false-positive cross-camera links on strong band |
| **Re-ID Ranking** | Appearance Pair AP | **71.0%** (0.710) | > 65.0% | Calibrated OSNet cosine similarity ranking |
| **Temporal Direction** | Arrow Causality Accuracy | **100.0%** (1.00) | 100.0% | Zero causality violations / backwards time flow |
| **Provenance Integrity** | Evidence Completeness | **100.0%** (1.00) | 100.0% | Every graph edge has source citations & raw hashes |
| **Reconstruction Order** | Kendall's $\tau$ Concordance | **1.00** (Perfect) | > 0.90 | 100% agreement with physical chronological transit |
| **Timestamp Alignment** | Mean Deviation | **0.007s** (7 ms) | < 0.50s | Frame-accurate wall-clock temporal synchronization |
| **Target Retrieval** | Red Backpack F1-Score | **1.00** (P=1.0, R=1.0) | > 0.80 | Multimodal retrieval across audio, photo & CCTV |

---

## 🎓 Technical Viva & Jury Panel Defense Dossier

### Q1: Why YOLOv8 + ByteTrack instead of DeepSORT or FairMOT?
**Answer:**
1. **Separation of Association and Feature Computation**: DeepSORT computes appearance embeddings on every single frame, creating severe GPU memory bottlenecks (VRAM thrashing) on a 4 GB laptop GPU. ByteTrack associates detections primarily via motion (Kalman Filter + high/low confidence IoU matching), requiring zero deep feature extraction during video decoding.
2. **Robustness to Low-Score Occlusions**: DeepSORT discards low-confidence bounding boxes, leading to frequent ID fragmentation when subjects are occluded. ByteTrack retains second-tier detections ($0.10 \le \text{conf} < 0.35$) and matches them with existing tracks, maintaining continuity even during heavy pedestrian occlusion.
3. **Hardware Efficiency**: YOLOv8 Nano (`yolov8n.pt`) with ByteTrack runs at 35–45 FPS in fp16 on the RTX 3050 Laptop GPU, comfortably within 1.2 GB of VRAM.

---

### Q2: Why OSNet trained on MSMT17 instead of standard ResNet50 or facial recognition?
**Answer:**
1. **Ethical & Legal Safeguards**: Facial recognition in public CCTV is legally restricted in many jurisdictions (e.g. EU AI Act High-Risk, US DOJ guidelines) and suffers from extreme degradation at low CCTV resolutions (faces < 20×20 px). TRACE-AI is strictly **anonymous**, tracking phenotypic appearance (clothing, stature, gear) rather than biometric identity.
2. **Omni-Scale Feature Representation**: Standard ImageNet-trained models (e.g. ResNet50) capture global object categories (dog vs cat) rather than fine-grained intra-class re-identification. OSNet (Omni-Scale Network) uses multi-stream residual blocks capturing features at multiple spatial scales simultaneously (shoes, jacket patterns, shoulder bags), which is essential for matching identical persons across varying camera distances.
3. **Domain Transfer**: MSMT17 is the largest, most challenging multi-scene multi-time pedestrian dataset, featuring indoor/outdoor transitions, shadows, and angle shifts, matching our real-world 5-camera test scenario.

---

### Q3: How does the system handle camera transit constraints and prevent physically impossible links?
**Answer:**
1. **Configurable Camera Transit Windows**: The database maintains `camera_transitions` specifying $(\min_{\text{transit}}, \max_{\text{transit}})$ time bounds and field-of-view overlap flags between adjacent cameras.
2. **Causality & Transit Validation**: Even if two visual crops yield high appearance similarity ($> 0.85$), if the timestamp difference $\Delta t$ is negative (time-reversed) or outside $[\min, \max]$, the link is automatically downgraded to **"Timing Conflict"** with an explainable warning.
3. **Wall-Clock Time Synchronization**: The system transforms source-relative frame offsets into unified UTC/local wall-clock timestamps using verified camera start anchors.

---

### Q4: How does the Evidence Graph detect investigative contradictions (C1 through C6)?
**Answer:**
The graph engine (`services/evidence_graph/engine.py`) continuously derives logical constraints:
- **C1 (Location-Simultaneity)**: Flags if the same entity track is hypothesized at two distinct spatial locations at the exact same moment ($\Delta t < 5\text{s}$).
- **C2 (Category Mismatch)**: Flags identity proposals attempting to link disjoint object classes (e.g. `person` linked to `car`).
- **C3 (Decision Conflict)**: Detects human reviewer contradictions (e.g. an observation marked both "Approved" and "Rejected" across different reviews).
- **C4 (Transit Window Violation)**: Highlights handoffs exceeding the physical transit capability between camera locations.
- **C5 (Temporal Impossibility)**: Catches reverse causality loops in proposed incident timelines.
- **C6 (Conflicting Witness Statements)**: Highlights when speech evidence contradicts photographic or CCTV presence.

---

### Q5: What is the Multimodal Correlation mechanism?
**Answer:**
1. **Audio Transcription & Keyword Alignment**: Faster-Whisper transcribes witness calls and extracts speech segments. The cross-modal engine searches for lexical aliases (e.g. "backpack", "rucksack", "bag") and temporal overlaps with visual sightings.
2. **Evidence Graph Edges**: When speech coincides with a visual sighting within $\pm 10\text{s}$, a `HEARD_DURING` edge is established. If the spoken keywords corroborate the detected object category, a `SUPPORTS` edge is formed with full textual provenance.
3. **Photo Evidence Ingestion**: High-resolution crime scene photographs are cryptographically registered (SHA-256), YOLO-analyzed, and linked to CCTV keyframes via `POSSIBLY_SAME_OBJECT` or `RECOVERED_EVIDENCE` edges.

---

### Q6: How does the system assist human investigators without making autonomous legal conclusions?
**Answer:**
In accordance with digital forensics standards (ISO/IEC 27037 and NIST SP 800-86):
1. **AI Proposes, Human Decides**: Model outputs are explicitly marked **"AI Finding (Unverified)"** in amber. Only an investigator clicking **"Approve"** transitions findings to **"Investigator-Verified"** in emerald green.
2. **Cryptographic Chain of Custody**: All evidence files are hashed with SHA-256 upon intake. An interactive audit tool recomputes hashes directly from disk to detect file corruption or tampering.
3. **Immutable Audit Logging**: Every status change, note, and threshold adjustment is appended to `audit_logs` with investigator identity and timestamp, exported as court-ready documentation.

---

## 🌐 The Unified Visual Intelligence Platform (3 Workspaces)

TRACE-AI operates as a single unified application with three isolated workspaces:

1. **INVESTIGATE Workspace**: Professional Crime Scene Investigation & Digital Forensics.
   - Multi-Camera CCTV Grid, Cryptographic Chain of Custody (SHA-256), YOLOv8 + ByteTrack detection, Faster-Whisper audio forensics, Multimodal Evidence Knowledge Graph, Contradiction Engine (C1-C6), and formal PDF report generation.
2. **FIND Workspace**: Smart Home & Retail Shop Object Finder.
   - Intelligent search across recorded home and retail footage, Last Visible Appearance cards, isolated FIND knowledge graph, and timestamped appearance lists.
3. **PROTECT Workspace**: Real-Time CCTV Intelligence, Threat Assessment & Emergency Escalation.
   - **5-Stage Verification Pipeline**: Initial Detection ➔ Temporal Verification (frame persistence $\ge 3$, dwell, cooldown) ➔ Security Rule Evaluation ➔ Contextual Assessment ➔ Dual Scoring (`AI Detection Confidence` $0-100\%$ vs `Incident Risk Score` $0-100$).
   - **12 Independent Detection Tests**: Zone intrusion, unauthorized entry, prolonged loitering/dwell, after-hours lockdown breach, repeated breach attempts, physical confrontation, weapon-like observation, abandoned object, camera tampering/occlusion, camera disconnection, crowd surge, and cross-camera multi-event correlation.
   - **5-Tier Intelligent Alert Classification**: `INFORMATIONAL` (0-24), `LOW` (25-44), `MEDIUM` (45-64), `HIGH` (65-84), `CRITICAL` (85-100).
   - **Smart Notification System**: Rich payloads with alert metadata, dual scores, evidence snapshot, and recommended verification actions across In-App and Simulation Sandbox channels.
   - **Acknowledgement & Lifecycle Tracking**: Strict operational separation between viewing (`READ`) and accepting responsibility (`ACKNOWLEDGED`). Lifecycle: `GENERATED` ➔ `SENT` ➔ `DELIVERED` ➔ `READ` ➔ `ACKNOWLEDGED` ➔ `UNDER_REVIEW` ➔ `RESOLVED` / `ESCALATED`.
   - **Emergency Escalation Engine**: Automated supervisor escalation on response timeout (`CRITICAL` 30s, `HIGH` 120s, `MEDIUM` 300s). Strict Human-In-The-Loop protocol: emergency dispatch authorization requires explicit operator confirmation under protocol `EOP-SEC-01`, officer identification, and justification notes (autonomous police calling is strictly blocked).
   - **Cross-Camera Incident Correlation & Graph**: Correlates multi-camera transits into unified incident packages (`protect_incidents`) and visualizes them on the topological network graph (`build_protect_evidence_graph`) with 5-tier severity colors.


