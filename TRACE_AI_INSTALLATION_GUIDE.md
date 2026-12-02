# TRACE-AI installation and running guide

For one Windows 11 machine. The reference machine is an AMD Ryzen 7 with 16 GB RAM and an NVIDIA
RTX 3050 Laptop GPU (4 GB). TRACE-AI also runs on the CPU only, more slowly.

## 1. Software

| Component | Version in use | Notes |
|---|---|---|
| Python | 3.11.9 | Use a virtual environment in `.venv` |
| NVIDIA driver + CUDA runtime | CUDA 12.6 wheels | Only for GPU detection; PyTorch brings its own CUDA runtime |
| PyTorch / TorchVision / TorchAudio | 2.11.0+cu126 / 0.26.0+cu126 / 2.11.0+cu126 | Install from the CUDA 12.6 index (below) |
| Ultralytics | 8.4.203 | YOLOv8n weights: `yolov8n.pt` in the project root |
| Streamlit | 1.67.0 | |
| Faster-Whisper / CTranslate2 | 1.2.1 / 4.8.5 | Model files in `models/whisper_tiny` (only tiny is installed) |
| OpenCV, PyAV, NetworkX, PyVis, pandas, NumPy, ReportLab, Pillow, psutil | see `requirements.txt` | |
| Blender (optional) | 5.3.0 at `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` | Only for compiling 3D reconstructions; without it, 3D compile tests are skipped |

## 2. Install

```powershell
cd <project-root>
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# GPU build of PyTorch (skip the --index-url line for a CPU-only machine)
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model files that are not installed by pip:
- `yolov8n.pt`: Ultralytics downloads it on first use if it is missing.
- `models/whisper_tiny`: Faster-Whisper tiny. Larger sizes (base, small) can be placed in
  `models/whisper_base` etc. TRACE-AI uses only installed sizes and says which model ran.
- `models/Cnn14_mAP0.431.pth` (PANNs) and `models/osnet_x1_0_msmt17.pth` (re-identification):
  `.\.venv\Scripts\python.exe -m evaluation.download osnet` fetches the re-ID weights.

Check the GPU:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run

```powershell
cd <project-root>
.\.venv\Scripts\streamlit.exe run app.py
```

Open the address Streamlit prints (by default http://localhost:8501). The first start applies any
pending database migrations to `database/investigation_master.db`. **Back up the `database/` and
`outputs/` folders before upgrading the code.**

## 4. Settings (environment variables)

| Variable | Default | Effect |
|---|---|---|
| `TRACE_AI_MAX_UPLOAD_MB` | 2048 | Largest accepted upload (Streamlit's own limit is `server.maxUploadSize` in `.streamlit/config.toml`) |
| `TRACE_AI_GPU_BATCH_SLOTS` | 1 | Long GPU jobs allowed at the same time |
| `TRACE_AI_GPU_WAIT_S` | 120 | Seconds a job waits for the GPU before running on the CPU |
| `TRACE_AI_GPU_MIN_FREE_MB` | 400 | Below this free GPU memory, jobs use the CPU |
| `TRACE_AI_UPLOAD_DIR`, `TRACE_AI_OUTPUT_DIR`, `TRACE_AI_DATABASE_DIR`, `TRACE_AI_MASTER_DB`, `TRACE_AI_EVENTS_DB`, `TRACE_AI_CROSS_CAMERA_DB`, `TRACE_AI_CROSS_MODAL_DB` | project folders | Relocate data (the tests use these to isolate themselves) |

## 5. Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

The tests use temporary databases and folders. Some older suites copy the real case database
into a temporary folder and read today's case contents. For the strongest isolation, run the suite
in a copy of the project folder. Results: see `TRACE_AI_TEST_REPORT.md`.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "CPU (no CUDA device)" in Settings | PyTorch CPU build or driver missing: reinstall torch from the cu126 index |
| "CPU (the GPU was busy with another job)" | Another long GPU job held the slot longer than `TRACE_AI_GPU_WAIT_S`; expected, results are the same, only slower |
| Transcription says "tiny (requested base; only tiny is installed)" | Only the tiny Whisper model is installed; place another size under `models/whisper_<size>` |
| 3D build: "Blender not found" | Install Blender 5.3 at the path above |
| An upload fails with HTTP 403 | XSRF protection is on (since 2026-11-29). Open the app at the address Streamlit prints, in a normal browser tab; a proxy or another host name that drops Streamlit's `_streamlit_xsrf` cookie makes uploads fail |
| An upload was "rejected by Gatekeeper" | The file is not a readable video; it is kept in `outputs/quarantine/<date>/` with the reason |
