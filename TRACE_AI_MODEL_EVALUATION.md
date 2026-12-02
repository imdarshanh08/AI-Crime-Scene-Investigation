# TRACE-AI model evaluation plan (for approval before any install)

Prepared 2026-11-29 under directive section 4. **Nothing here has been installed or purchased.** Accuracy
figures are deliberately not quoted from memory: every candidate must be measured on TRACE-AI's own
data with the protocol in section 6 before it can replace or join a production model. Commercial
prices change; they must be checked at decision time.

## 1. Constraints that decide the shortlist

| Constraint | Value | Consequence |
|---|---|---|
| GPU | RTX 3050 Laptop, 4 GB VRAM; the driver spills oversized allocations into system RAM (measured) | Models must fit in about 3 GB with the YOLO detector loaded, or run on the CPU; one GPU job at a time (`gpu_coordinator`) |
| RAM / CPU | 16 GB, Ryzen 7 | CPU inference is acceptable for audio and NLP, not for dense video |
| Evidence privacy | Case evidence must not leave the machine without an explicit decision | Cloud APIs need written approval per case or data class; offline models preferred |
| Prohibitions | D8: no face recognition, no person or speaker identification, no guilt labels | Speaker work is limited to anonymous turns; re-identification stays a tentative association (C7) |
| Licences | Ultralytics (YOLOv8, YOLO-World) is AGPL-3.0; most research models are MIT or Apache-2.0; some weights are gated or non-commercial | Licence review before distribution |

## 2. FIND: open-vocabulary search and reference-image matching (Milestone 4)

| Candidate | Type | Fit on 4 GB | Licence | Notes |
|---|---|---|---|---|
| **YOLO-World (small)** | Open-vocabulary detector (text prompts) | Yes (small variant) | AGPL-3.0 (same as current YOLO) | Works inside the installed Ultralytics package; needs its weights and a CLIP text encoder. First choice for "find a red umbrella" style queries |
| **OpenCLIP ViT-B/32** | Image-text embeddings | Yes | MIT (code); weights per dataset licence | Reference-photo similarity (replaces the colour histogram, FND-SIM) and text-to-crop ranking; enables FND-FAISS later |
| OWLv2 (base) | Open-vocabulary detector | Borderline; slower | Apache-2.0 | Strong zero-shot detection; heavier than YOLO-World |
| Grounding DINO (tiny) | Open-set detector | Borderline | Apache-2.0 | Good phrase grounding; slow for video |
| Florence-2 (base) | Vision-language (detect, caption) | Yes | MIT | Versatile but per-frame cost is high; better for keyframes than video |
| Cloud vision APIs (Google, AWS, Azure) | Hosted labels / object tracking | n/a | Commercial | Sends footage off the machine; needs approval; cost per minute of video |
| Multimodal LLM APIs (Claude, GPT, Gemini) | Describe a frame or crop | n/a | Commercial | Useful for keyframe description by an investigator on demand, never as a detector of record; privacy approval needed |

**Recommendation:** evaluate YOLO-World-s plus OpenCLIP ViT-B/32 first (offline, fit the GPU, no
new licence class for YOLO-World). FAISS only once more than about 100 000 embeddings exist.

## 3. Audio: diarization, ASR upgrade, language ID (Milestones 7-8)

| Candidate | Purpose | Fit | Licence | Notes |
|---|---|---|---|---|
| **pyannote.audio 3.x** | Speaker diarization (anonymous turns) | GPU or CPU | MIT code; pretrained pipelines gated on Hugging Face (terms acceptance and token) | Best-known open pipeline; gated download needs your approval and an account |
| SpeechBrain ECAPA + clustering | Anonymous speaker embeddings, clustered | CPU | Apache-2.0 | Fully offline alternative; clustering quality must be measured |
| NVIDIA NeMo diarization | Diarization | GPU | Apache-2.0 | Heavier install |
| **faster-whisper small / medium** | Better transcription and language ID than `tiny` | small: yes; medium: int8 likely | MIT | Same engine already installed; only new weights. Large-v3 probably exceeds the GPU budget, so it would need the CPU (slow) |
| Cloud speech APIs (AWS, Google, Azure, AssemblyAI, Deepgram) | ASR plus diarization | n/a | Commercial | Audio leaves the machine; approval and cost per hour |

Rule: diarization output is "Speaker A/B" per recording only. Linking speakers across recordings
or to people is prohibited (D8, Q2).

## 4. Language: named entities, topics (NLP-NER, NLP-TOP)

| Candidate | Purpose | Fit | Licence | Notes |
|---|---|---|---|---|
| **GLiNER (small/medium)** | Zero-shot NER with investigator-chosen labels | CPU | Apache-2.0 | Labels like "vehicle", "place", "time" chosen per case; multilingual variants exist |
| spaCy (`en_core_web_sm` / `xx_ent_wiki_sm`) | Classic NER | CPU, small | MIT | Fast, fixed label set, weaker on noisy transcripts |
| Transformers token classifiers (XLM-R NER) | Multilingual NER | CPU slow, GPU ok | Apache-2.0 / MIT | Heavier dependency |
| BERTopic + sentence-transformers | Topics | CPU | MIT | Only after more transcripts exist; current word and phrase counts suffice for now |

## 5. Re-identification in FIND (FND-REID)

OSNet (installed, used in INVESTIGATE for people) is not suitable for objects. For objects, CLIP
image embeddings (section 2) give appearance similarity across cameras. Any match is a tentative
association with uncertainty (C7), never identity.

## 6. Evaluation protocol (needed for every candidate)

1. **Data:** a labelled TRACE-AI evaluation set: CCTV clips with object boxes and track IDs (FND-BENCH),
   speech recordings with reference transcripts and speaker-turn labels, transcripts with entity labels.
   This data does not exist yet and is the main blocker; it can be created by labelling a copy of
   case-like footage (no real case evidence leaves the machine).
2. **Metrics:** detection precision, recall, F1 and mAP@0.5 per query class; tracking ID switches;
   retrieval recall@k for reference-image search; WER per language; diarization error rate; NER
   precision, recall and F1 per label.
3. **Cost:** load time, peak VRAM and RAM, frames or seconds of audio per second, through
   `gpu_coordinator`, on this machine.
4. **Acceptance:** a candidate replaces or joins a production model only if it beats the current one
   on the same data, by a margin set before the test, within the hardware budget, with an approved
   licence. Results go into `TRACE_AI_BENCHMARK_REPORT.md`.

## 7. Decisions requested

| Decision | Options | Recommended |
|---|---|---|
| Install YOLO-World-s and OpenCLIP ViT-B/32 weights (offline) for evaluation | approve / defer | Approve for evaluation on non-case footage |
| pyannote gated models (Hugging Face account, terms) | approve / use SpeechBrain offline instead | SpeechBrain first (no gated terms); pyannote if it underperforms |
| faster-whisper small (and medium int8) weights | approve / defer | Approve; same engine, offline |
| GLiNER small for NER | approve / defer | Approve; CPU, offline |
| Any cloud API (vision, speech, LLM) | per-case written approval / never | Never for case evidence by default; possible for synthetic test data |
| Creating a labelled evaluation set | approve effort | Required before any accuracy claim |

## 8. Update 2026-11-29 evening: additional candidates, what can be used without installing, datasets

Licences below are as commonly published; **re-check each at download time**. No accuracy figure is quoted:
each must be measured on TRACE-AI data (section 6).

### 8.1 Already available in the environment (no install)

| Capability | What | Status in TRACE-AI |
|---|---|---|
| Trackers | Ultralytics 8.4 bundles ByteTrack, BoT-SORT (ReID off), OC-SORT, OC-SORT variants | ByteTrack default; BoT-SORT and OC-SORT selectable since 2026-11-29 (VIS-TRK). Not benchmarked |
| Detector | YOLOv8n COCO (`yolov8n.pt`) | Production default |
| ASR / VAD | faster-whisper tiny (local), Silero VAD | In use |
| Sound events | PANNs CNN14 (CPU) | In use, scores unverified (D2) |
| Audio decode | PyAV, torchaudio | Used for the per-channel analysis (AUD-CH) |

### 8.2 Visual candidates (install or download = owner approval)

| Candidate | Use | Licence | 4 GB fit | Note |
|---|---|---|---|---|
| YOLO11n / YOLO11s | Drop-in successor detector | AGPL-3.0 (Ultralytics) | Yes | Same package; only weights. First benchmark against YOLOv8n |
| YOLO-World-s | Open-vocabulary FIND queries | AGPL-3.0 | Yes | Already recommended (section 2) |
| RF-DETR (base) | Transformer detector, small objects | Apache-2.0 | Likely | New pip package; heavier than YOLO-n |
| Grounding DINO (tiny) / OWLv2 | Phrase grounding | Apache-2.0 | Borderline | Keyframes only, not dense video |
| Florence-2 (base) | Captions, grounding, **OCR** | MIT | Yes | Could also cover OCR (section 9) |
| OpenCLIP ViT-B/32 / SigLIP (base) | Reference-image and text retrieval | MIT / Apache-2.0 | Yes | Replaces colour histogram similarity; FAISS only past ~100k vectors |
| SAM2 (tiny) | Object masks for crops / 3D | Apache-2.0 | Yes (tiny) | Only where segmentation changes a result |

### 8.3 Audio candidates

| Candidate | Use | Licence | Fit | Note |
|---|---|---|---|---|
| SpeechBrain ECAPA-TDNN | Anonymous speaker embeddings, clustering | Apache-2.0 | CPU | Offline; recommended before pyannote |
| WeSpeaker (ResNet34) | Speaker embeddings / diarization | Apache-2.0 | CPU/GPU | Alternative to ECAPA |
| pyannote.audio 3.x | Diarization pipeline | MIT code, gated weights | GPU/CPU | Needs Hugging Face terms (approval) |
| AASIST / AASIST-L | Spoof (synthetic / converted voice) screening | MIT | CPU | Trained on ASVspoof; domain shift to phone/CCTV audio expected; screening only |
| DeepFilterNet 3 | Speech denoising | MIT / Apache-2.0 | CPU | Enhancement copies only, never replaces the original |
| Demucs (htdemucs) | Source separation, voice isolation | MIT | GPU borderline | Long files on CPU are slow |
| faster-whisper small / medium int8 | Better ASR and language ID | MIT | small yes | Weights only |

### 8.4 OCR (owner decision pending; nothing installed)

RapidOCR (onnxruntime, Apache-2.0; dry run: adds pyclipper, rapidocr-onnxruntime, shapely, six, changes nothing
installed) is the lightest option because onnxruntime is already present. Alternatives: Tesseract (separate binary),
PaddleOCR (heavier), docTR, Florence-2 OCR task. **Awaiting explicit owner approval; the auto-mode permission check
refused the install.**

### 8.5 Datasets for development benchmarks (download = owner approval; never mixed with case evidence)

| Dataset | Use | Licence / access (verify) |
|---|---|---|
| MOT17 / MOT20 | Tracker comparison (HOTA, IDF1, ID switches) | CC BY-NC-SA 3.0, research |
| UCF-Crime | Surveillance anomaly clips | Research use |
| ShanghaiTech Campus | Surveillance anomaly | Research use |
| LVIS / Objects365 (subsets) | Long-tail object classes for FIND | LVIS annotations CC BY 4.0 (COCO images); Objects365 research licence |
| VisDrone | Small objects (different viewpoint) | Research use |
| AudioSet (balanced) / FSD50K / ESC-50 | Sound-event classes | AudioSet labels CC BY 4.0 (YouTube media); FSD50K per-clip CC; ESC-50 CC BY-NC |
| AMI | Diarization (DER) | CC BY 4.0 |
| LibriSpeech | Clean ASR baseline (WER) | CC BY 4.0 |
| ASVspoof 2019/2021 | Spoof detection (EER) | Research licence, registration |

The first benchmark to build without any install: a small labelled TRACE-AI FIND set (CCTV-like clips with object
boxes) from **non-case** footage, to compare YOLOv8n against any approved candidate and the three bundled trackers.

---

## Executed Benchmark Record — `find_v2` (`Existing Synthetic/Benchmark Evaluation`, 2026-12-01)

- **Artifact root:** `evaluation/find_benchmark/v2/`, `outputs/benchmarks/find_v2/` (`REPORT.md`, `results_scored.json`, scorer `2.0.0`, dataset fingerprint `88d646fd7e25d62a`).
- **Scope & Status:** **`Existing Synthetic/Benchmark Evaluation`** on local datasets (`coco128` original + synthetic `blur`/`low_light`/`jpeg_q20`/`down_up`, and `Market-1501` `n = 3362`); **planned real-world CCTV footage validation has not yet been performed** (zero COCO dataset leakage mitigation beyond separating non-case eval files).
- **Environment isolation:** Project `.venv` unchanged; CLIP/SigLIP evaluation executed in separate `<USER_HOME>/trace-ai-tools/clip-eval-venv` (`open_clip_torch 3.2.0`, `timm 1.0.31`) reading weights from `<USER_HOME>/trace-ai-tools/clip-eval-models`. Nothing integrated into FIND.

| Track / Metric | Baseline / Model | Result | Notes |
|---|---|---|---|
| **T1 Class Queries** (`coco128` original, `n = 31`) | FIND YOLOv8n | mAP `0.621 [0.525, 0.699]`, P@1 `0.903`, R@10 `0.616`, MRR `0.952`, FP@10 `0.71` | Degraded mAP `0.389`–`0.430` |
| **T1 Class Queries** (`coco128` original, `n = 31`) | CLIP ViT-B/32 (zero-shot) | mAP `0.476 [0.386, 0.570]`, P@1 `0.677`, FP@10 `6.65` | Delta vs FIND `-0.145 [-0.243, -0.040]` |
| **T1 Class Queries** | SigLIP ViT-B/16 (zero-shot text) | `NOT EXECUTED` | Tokenizer requires `transformers` |
| **T1 Natural Phrasings** (`n = 33`) & **Negatives** (`n = 5`) | FIND vs CLIP ViT-B/32 | FIND: `24/33` mapped (`0` substitutions, `9` `UNSUPPORTED_CLASS`), mean AP `0.321`, `5/5` negatives refused; CLIP: mean AP `0.355` (always returns top-K) | Synonym fallback defect (`KI-21` style) did not trigger substitutions on this set |
| **T2 Object Detection** (`IoU >= 0.5`, `conf >= 0.25`) | YOLOv8n | Original Precision `0.725`, Recall `0.502` (small `0.211`, medium `0.552`, large `0.772`) | Degraded Recall `0.294`–`0.343` |
| **T3 Cross-Crop Re-ID** (`Market-1501`, `n = 3362`) | FIND HSV histogram | Rank-1 `0.024`, mAP `0.007` | Poor discrimination across lighting/viewpoints |
| **T3 Cross-Crop Re-ID** (`Market-1501`, `n = 3362`) | CLIP ViT-B/32 | Rank-1 `0.094`, mAP `0.025` | Peak VRAM `778.0 MB` |
| **T3 Cross-Crop Re-ID** (`Market-1501`, `n = 3362`) | SigLIP ViT-B/16 | Rank-1 `0.203`, mAP `0.063` | Peak VRAM `1265.2 MB` |
| **T3 Cross-Crop Re-ID** (`Market-1501`, `n = 3362`) | OSNet-x1.0 (MSMT17) | Rank-1 `0.570`, mAP `0.304` | Peak VRAM `547.9 MB`; strong upgrade candidate over HSV within RTX 3050 4 GB budget (YOLOv8n `45.2 MB`) |
