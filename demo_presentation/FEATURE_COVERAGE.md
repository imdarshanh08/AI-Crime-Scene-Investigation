# Feature-to-evidence coverage matrix (verified 6 December 2026)

Status words: **PASS** - runs on this case evidence inside the TRACE-AI UI/services and gives a meaningful result.
**PARTIAL** - runs, but with a material limitation shown in the table, or reachable but not exercised end-to-end in
this verification. **NOT READY** - cannot be demonstrated with what is installed/authorised.
Every result quoted comes from `ACTUAL_RESULTS.md` (real runs on the real database, 51 steps, 0 failed) or from the
UI smoke run (every page opened with each case active: 0 exceptions).

## FIND (HOME mode)

| Feature | Inputs needed | Evidence available | Can access? | Executes? | Actual result | Limitations | Status |
|---|---|---|---|---|---|---|---|
| HOME footage library + integrity gate | Registered HOME footage | `Missing Wallet - MW_footage...` (30.5 s), `Missing Keys - MK_footage...` (16.2 s) | Yes, Step 1 selector | Yes | Both listed; integrity gate passes before search | Stock clips (staged, handheld) - not fixed CCTV | PASS |
| Stored reference photo (new) | Photo in reference store | `MW_reference_photo_wallet.jpg`, `MK_reference_photo_keys.jpg` | Yes, "Or use a stored reference photo" | Yes | Becomes the active reference; search reports `reference photo used: True` | Colour similarity only, never identity | PASS |
| Exact search "wallet" / "keys" | COCO class | Wallet + keys footage | Yes | Yes | `UNSUPPORTED_CLASS` - no substitute detection run (honest refusal) | YOLO11s COCO has no wallet/keys class | PASS (correct refusal) |
| Missing Wallet - proxy search | Opt-in proxy + reference | Wallet footage | Yes (proxy checkbox) | Yes | 39 PROXY candidates (book / cell phone / handbag), first at 6.88 s, "NOT verified as 'wallet'" | A wallet is detected as a *cell phone*-like object; lead only | PARTIAL |
| Missing Keys - proxy search | Opt-in proxy + reference | Key-handover footage | Yes | Yes | 1 PROXY candidate (remote / scissors) at 0.4 s, "NOT verified as 'keys'" | Keys are never detected as keys; one weak proxy lead. A different clip would not fix this: the detector has no key class | NOT READY (for finding keys); refusal path demonstrable |
| SHOP mode | Requirement brief | - | Button disabled | No | "Coming Soon" | Decision: inactive | NOT READY (by decision) |

## INVESTIGATE

| Feature | Evidence used | Executes? | Actual result | Limitations | Status |
|---|---|---|---|---|---|
| Case creation / selection / revisit | Both cases | Yes | Cases appear in "Active investigation case"; 12 and 14 exhibits; re-opening shows the same data | - | PASS |
| Intake: SHA-256, Gatekeeper lifecycle, INTAKE custody | 26 exhibits | Yes | Exactly 1 INTAKE (or LINK) custody event per exhibit; integrity_check ok, no FK errors | - | PASS |
| Same-case duplicate prevention | Re-upload of a case file | Yes | "already registered as CAM-xx in this investigation" | - | PASS |
| **Cross-case reuse (fix for the Theft dead end)** | VIRAT file held by DEMO-DF-CASE01; ESC-50 footsteps | Yes | Upload is refused as a duplicate but offered as a link; "Link to this investigation" creates a case-own exhibit pointing to the same verified original, `LINKED_EXISTING_EVIDENCE` custody event, original case unchanged (tested; footsteps clip linked during setup) | Link re-verifies the original's SHA-256; a changed original is refused and escalated | PASS |
| Video forensic examination (11 tests) | All 7 CCTV | Yes (at intake) | RB altered: POTENTIAL_TAMPERING (38 continuity indicators). JST altered: NO_ANOMALY | Missed the clean JST cut on its own; flags the genuine CAVIAR originals (MPEG-1 timestamp gaps) and the Mixkit living-room original (39 continuity indicators) - false positives on originals | PARTIAL |
| Option A - export comparison vs registered original | Altered vs original | Yes | JST: HIGH FORENSIC CONCERN (container, codec, CFR/VFR, bitrate differ). RB: NO SIGNIFICANT ANOMALY (same encoding profile) | Compares export properties, not content | PASS |
| Option B - Digital Forensics workflow | Original + altered | Yes | Mirrors the video examination verdicts above | Inherits its limitations | PASS |
| **Option C Mode 3 - compare with original** | Altered vs original (both cases) | Yes | JST: HIGH FORENSIC CONCERN, 108 original frames missing in 1 segment (+2 reorderings). RB: HIGH FORENSIC CONCERN, 99 missing frames, 10 unmatched frames | Needs the original registered in the same case | PASS |
| CCTV detection + ByteTrack | 7 CCTV | Yes | JST: persons (19/19/26 obs). RB living room: person, handbag, backpack, tv, couch, laptop (altered copy) | YOLO/ByteTrack results are ESTIMATED; the CAVIAR bag is mostly not detected (small, low-res) | PASS |
| Photo detection | Scene/object photos | Yes | RB: person x2, tv, cell phone; laptop + cell phone + mouse in reference photo; door lock -> "skateboard" (wrong class) | Low-res CAVIAR stills give no detections | PARTIAL |
| Image forensics - SHA-256 / EXIF | Door lock original vs EXIF-dated copy | Yes | Altered copy: DF_IMG_EXIF **WARNING** - DateTimeOriginal 2026:12:05 03:05:00 differs from DateTimeDigitized 2014:03:13 18:57:54. Original: PASS | Fixed today: EXIF capture dates were not being read at all (sub-IFD) | PASS |
| Image forensics - ELA | Necklace original vs copy-move edit | Yes | Both PASS (edited copy p95 0.0 vs original 3.0) | **Copy-move edit NOT detected** - ELA only sees recompression differences | PARTIAL |
| Speech transcription (Whisper base, CPU) | 4 synthetic voice recordings | Yes | Accurate English transcripts; the JST altered copy shows the phrase "When he turned back, the bag was gone" twice; the RB altered copy lacks "two people in dark clothes and face coverings" | Synthetic voices; transcripts are ESTIMATED | PASS |
| Audio integrity examination | Original + altered voice recordings | Yes | JST altered vs original: HIGH_CONCERN - duplicated segment (strong) at 31.8 s. RB altered: HIGH_CONCERN at 28.79 s | Both synthetic originals are also flagged (exact digital silence produced by the TTS engine) - so the RB pair is not cleanly separated; ENF and spoofing are not implemented | PARTIAL |
| Acoustic forensics (waveform, spectrogram, clipping/silence) | 6 audio files | Yes | DF_AUD_AUDIT PASS on all; page lists every case recording | - | PASS |
| Document & artifact forensics | 4 statement pages | Yes (investigator transcription) | Text + times extracted (e.g. 16:10, 16:25; 02:30, 09:40) and filed as artifacts | **OCR not installed** (needs owner approval); document-type labels are wrong for 2 of 4 (e.g. "VEHICLE_OR_TRANSIT_DOCUMENT") | PARTIAL |
| Evidence graph | Whole case | Yes | JST 118 nodes / 171 edges; RB 306 nodes / 491 edges; 0 contradictions; 0 broken references | Centrality is not evidence | PASS |
| Event timeline | Anchored CCTV starts | Yes | Page renders for both cases; "Alerts and acoustic events" tab: JST 16, RB 6 acoustic-event items | Fixed today: the alerts query failed on every case (missing `protect_alerts.investigation_id`) | PASS |
| Chain of custody / review / audit trail | All exhibits | Renders; custody verified by query | Custody complete; review page lists the case files | Review decisions not clicked in this run (covered by unit tests) | PASS |
| PDF report | Whole case | Yes | Report PDFs generated (37-38 KB) | - | PASS |
| 3D incident reconstruction | Case CCTV + narrative | Page renders with case | Not executed for these cases in this verification | Schematic geometry only (C5) | PARTIAL |
| Hypothesis lab, coverage/blind spots, enhancement studio, workstation | Case | Pages render (0 exceptions) | Not executed for these cases | - | PARTIAL |

## PROTECT

| Feature | Evidence | Status | Note |
|---|---|---|---|
| Recorded replay of case CCTV ("CASE EVIDENCE" options) | Case CCTV of the active case | PASS | Exercised (AppTest, DB copy) on RB CAM 12: frame 250 (00:10) shows handbag 78%, tv, person, potted plant; "Quick Sweep" sampled 30 frames, 0 [SIMULATION] alerts (nothing entered the default zone). Read-only, simulation channel CAM-SIM-CASE |
| Threat rules, alert centre, local notifications | Simulation | PARTIAL | Existing feature; notifications are local only (LOGGED_LOCAL / SIMULATION_SANDBOX) |
| Live RTSP cameras | - | NOT READY | No physical cameras (NOT EXECUTED) |
| External notification / guard dispatch | - | NOT READY | Gated by decision C2 |
| TRACE-AI CENTRAL | - | NOT READY | Unbuilt (planned only) |

## Original / altered pairs - actual outcomes

| Pair | Alteration | Detected by | Not detected by |
|---|---|---|---|
| JST CAM-01 lobby video | 38.5-42.5 s removed (bag pickup), re-encoded H.264 | Option C Mode 3 (108 missing frames), Option A (export differs) | Standalone 11-test examination (NO_ANOMALY) |
| RB CAM 12 living-room video | 8-12 s removed, re-encoded | Option C Mode 3 (99 missing frames); standalone exam flags it | Option A (same encoding profile); note the original is flagged too |
| JST owner's call (synthetic) | Phrase duplicated | Audio examination: duplicated segment (strong), HIGH_CONCERN; transcript shows the repeat | Unified quick check (PASS) |
| RB neighbour's message (synthetic) | Words removed | Audio examination HIGH_CONCERN at the edit; transcript lacks the words | Not separable from the original by verdict (original also flagged) |
| RB door-lock photo | EXIF DateTimeOriginal changed | EXIF check WARNING (dates disagree) | ELA (pixels unchanged - correct) |
| JST necklace photo | Copy-move region edit | - | ELA / EXIF (NOT detected) |
