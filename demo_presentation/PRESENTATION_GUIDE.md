# Presentation guide - TRACE-AI (about 15-20 minutes, no network needed)

Everything below is already registered and analysed in the real database; the live steps re-run real analyses
(timings measured on this laptop). Nothing needs uploading during the demo. Say "fictional case, staged stock /
research footage" once at the start.

## Before the audience arrives (5 minutes)
1. Close other heavy programs. Start TRACE-AI as usual (`streamlit run app.py`) and open it in the browser.
2. Open each page once (Platform Hub, FIND, Evidence upload, Evidence graph) so models and caches are warm.
3. Keep `demo_presentation/FEATURE_COVERAGE.md` open in a second window for questions.
4. Wi-Fi is not required (all models and files are local).

## 1. Platform Hub (1 min)
- Show the three workspaces: FIND, INVESTIGATE, PROTECT. Mention TRACE-AI CENTRAL is planned only.
- Point out the rules: no face recognition, no person identification, no guilt labels; detections are ESTIMATED.

## 2. FIND - Missing Wallet, then Missing Keys (3 min)
1. "Launch FIND Workspace" -> "Enter HOME Environment" (SHOP shows "Coming Soon" - by design).
2. Step 1: choose **"Missing Wallet - MW_footage_wallet_on_train_mixkit22026.mp4"**.
3. Step 2: type `wallet`. The preview says it is not a COCO class. Tick **"Allow approximate proxy COCO classes"**.
   Under "Or use a stored reference photo" pick **MW_reference_photo_wallet.jpg**.
4. Step 3: run the search (about 10 s). Expected: ~39 PROXY candidates (cell phone / handbag / book), first at ~6.9 s,
   labelled "NOT verified as 'wallet'". Open a sighting and show the colour-similarity score.
   Say: *the detector has no wallet class; FIND gives an honest lead, not an identification.*
5. Switch footage to **"Missing Keys - ..."**, query `keys`, reference **MK_reference_photo_keys.jpg**.
   - Without proxy: UNSUPPORTED_CLASS, nothing is searched (an honest refusal).
   - With proxy (remote / scissors): 1 weak candidate. Say: *keys cannot be detected by this model; we show the
     limitation instead of faking a result* (this is NOT READY for real key-finding).

## 3. INVESTIGATE - Jewellery Shop Theft (6 min)
Select **Active investigation case -> Jewellery Shop Theft** (sidebar / Evidence upload).
1. **Investigation dashboard / Evidence repository**: 12 exhibits - lobby CCTV (original, earlier recording, the
   shortened "USB copy"), stills, catalogue photo + edited copy, owner's call (SYNTHETIC) + edited copy, footsteps
   sound, narrative and witness statement (SYNTHETIC). Each has a SHA-256 and a chain of custody.
2. **CCTV analysis**: open the lobby recording's detections (persons tracked; ESTIMATED). The bag is too small for
   reliable detection at 384x288 - say so.
3. **Evidence upload -> "Option C - Advanced CCTV Source Integrity"**: recording = `JST_CAM01_lobby_counter_ALTERED_
   segment_removed.mp4`, Mode 3 (compare with original) = `JST_CAM01_lobby_counter_ORIGINAL.mpg`. Run (~40 s).
   Expected: **HIGH FORENSIC CONCERN - 108 original frames missing** (the bag pickup).
   Then point out honestly: the stand-alone 11-test examination of the copy said NO_ANOMALY - *a clean cut is only
   found by comparing with the original*, and the genuine original itself raised MPEG timestamp indicators
   (false positive - indicators are not proof).
4. **Advanced acoustic forensics**: choose the owner's call ALTERED copy, set "Reference recording of the same
   scene" to the ORIGINAL and press "Run integrity examination" (~2 s); the stored result is also listed under
   "Stored examination".
   Expected: **HIGH_CONCERN - duplicated segment at ~31.8 s**. Play both; the transcript (Audio analysis) shows
   "When he turned back, the bag was gone." twice.
5. **Forensic integrity check -> Image forensics (EXIF & ELA)**: necklace original vs edited copy - both PASS.
   Say: *the copy-move edit is NOT detected by ELA; TRACE-AI does not claim to catch every edit.*
6. **Evidence graph**: whole case (118 nodes); filter by review status; show that a CCTV observation is ESTIMATED.
7. **Investigation reports**: generate the PDF (~3 s).

## 4. INVESTIGATE - Residential Burglary (4 min)
Select **Residential Burglary** (14 exhibits, three cameras with scenario start times 02:31:30 / 02:32:30 / 02:33:20).
1. **Event timeline**: anchored cameras on one clock; gate -> living room -> stairway.
2. **Forensic integrity check -> Image forensics**: door-lock photo ALTERED copy.
   Expected: **EXIF WARNING - DateTimeOriginal 2026:12:05 03:05:00 differs from DateTimeDigitized 2014:03:13**.
   The original passes. (Pixels were not changed, so ELA correctly sees nothing.)
3. **Evidence upload -> Option C Mode 3**: CAM 12 ALTERED vs ORIGINAL (~16 s): **HIGH FORENSIC CONCERN, 99 frames
   missing**.
4. **Audio analysis**: neighbour's message ORIGINAL vs ALTERED transcript - "two people in dark clothes and face
   coverings" is missing from the copy. The audio examination flags both files (the synthetic voice contains exact
   digital silence) - an example of why indicators need human review.
5. **Document & artifact forensics**: witness statement page - extracted times 02:30 and 09:40 (investigator
   transcription; OCR is not installed).
6. **Image evidence**: reference photo -> laptop, cell phone, mouse detected (ESTIMATED).

## 5. Cross-case evidence reuse (1 min) - the fix for "already registered in another investigation"
- Select the **Theft** case -> Evidence upload -> CCTV upload -> choose
  `D:\CrimeInvestigationAI\uploads\VIRAT_S_000200_01_segment_removed.mp4` (the file registered in Demo Lab case 01;
  the browser only reads it). Any file already held by another case behaves the same way.
- Message: already registered in another investigation; **"Link to this investigation"** button appears. Click it.
- The Theft case now has its own exhibit (shared verified original, nothing copied); the Evidence library shows
  "Linked (shared original, SHA-256 verified)"; custody shows LINKED_EXISTING_EVIDENCE. Uploading it again into
  Theft says it is already in this investigation.
  (This writes to the real Theft case - only do it if you want the link kept.)

## 6. PROTECT (2 min)
1. "Launch PROTECT Workspace" -> mode **RECORDED**.
2. "Recorded footage to replay" -> **CASE EVIDENCE · RB_CAM12_living_room_ORIGINAL.mp4** (Residential Burglary
   active). Press **+10 s** -> frame detections (handbag, tv, person). Press **Quick Sweep** (30 frames).
3. Show "Delivery is local only" - notifications are never sent externally; LIVE RTSP needs physical cameras
   (not tested here).

## Likely questions
- *Is this real CCTV?* CAVIAR lobby footage is genuine CCTV of an acted scene; Mixkit clips are staged stock
  footage; voices and statements are synthetic and labelled so. Sources: `SOURCES_AND_PAIRS.md`.
- *Does it identify the thief?* No - by design (no face recognition / identification).
- *Does it catch every edit?* No - see the pair table in `FEATURE_COVERAGE.md` (what was and was not detected).

## If something goes wrong
- A page error: re-select the case in the sidebar and reload the page.
- Long analysis: CCTV detection takes 1.5-3 minutes per case - show stored results instead of re-running.
- Everything can be rebuilt idempotently (`tools/presentation_cases/seed_cases.py`); backups are in
  `backup_presentation_readiness_20261206_182129/`.
