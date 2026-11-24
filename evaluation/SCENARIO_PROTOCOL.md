# Recording and labelling the evaluation scenario

This protocol produces a small, honest multimodal case whose ground truth you control.
Nothing in the application is tuned to it; the same pipeline processes any upload.

## 1. Plan (10 minutes)

* **Cameras:** 3–5 phones on stands (or laptops), each filming a different spot along one route
  (e.g. gate → corridor → stairs → canteen). Landscape, 720p or 1080p, fixed position, no zoom.
* **Actors:** 2–3 people. Give each a distinct, visible item:
  * Actor A carries a **red backpack** (target object).
  * Actor B wears a grey hoodie, no bag (a distractor that looks different).
  * Optional actor C wears similar dark clothes to A (a hard negative for re-ID).
* **Route and timing:** A walks the full route; B walks part of it in the opposite direction.
  Write down the real clock time for each camera start (see step 2) and roughly when each
  person passes each camera.
* **Speech:** at one camera, A says a sentence naming the object, e.g. *"I'll leave the
  backpack here."* Use the phone's own microphone (the audio track then shares that
  camera's clock).
* **Photos:** take 2 still photos at the scene: one of the backpack, one of the empty spot.

## 2. Record (15 minutes)

1. Synchronise: start all phones, then show the same wall clock or phone stopwatch to each
   camera. Note each camera's **recording start time** to the second.
2. Record 1–3 minutes per camera while the actors walk the route.
3. Copy the files to the PC **without** re-encoding (USB, not WhatsApp: messaging apps
   recompress video and change timestamps).

## 3. Process in the application

1. *Evidence upload*: upload all videos and the photos.
2. *Settings → Evidence sources*: enter each camera's verified recording start time and a
   location label (e.g. "Gate", "Corridor").
3. *Settings → Camera transit windows*: for each adjacent pair, enter min/max walking time
   (e.g. Gate↔Corridor 5–60 s). Tick "overlapping views" only if two cameras see the same spot.
4. *CCTV analysis*: run detection on all videos (classes: person, backpack, handbag).
5. *Audio analysis*: transcribe the camera that recorded the sentence.
6. *Image evidence*: analyse the photos.
7. *Event timeline*: generate candidate events.
8. *Incident reconstruction → Cross-camera links*: Find associations.

## 4. Label the ground truth (20 minutes)

*Evaluation & performance → Ground truth*:

* For every track, type the real identity (`actor A`, `actor B`, `red backpack`, ...). Use the
  **same name** across cameras. Tick *Not a real target* for false detections.
* Under "When each object is actually visible", add one row per identity per camera with the
  real visible interval in seconds from the start of that camera's recording, **including
  appearances the system missed**.

Label from the video, not from the system's proposals, to avoid confirmation bias.

## 5. Measure

*Evaluation & performance → Run benchmarks → End-to-end accuracy on labelled case footage*
(or `python -m evaluation.scenario`). This reports, from your labels:

| Area | Metrics |
|---|---|
| Tracking | false-track rate, fragmentation (ID-switch proxy), appearance recall |
| Cross-camera | precision, recall, F1, false/missed association rates for OSNet **and** the time+class and colour baselines |
| Evidence graph | identity-link precision/recall, temporal-direction accuracy, provenance completeness |
| Reconstruction | per-identity retrieval precision/recall, appearance-order Kendall tau, timestamp deviation |

Then ask, on *Incident reconstruction*: "Show me everything related to the red backpack",
"What happened between <start> and <end> PM?", "Are there any conflicting observations?",
and generate the PDF report.

## What not to do

* Do not use WhatsApp/Telegram-forwarded videos (recompressed; file times are receipt times).
* Do not enter guessed recording start times: an unknown start time is handled correctly
  (no time-based links); a wrong one creates false conflicts.
* Do not label using the system's crops alone; check the video.
