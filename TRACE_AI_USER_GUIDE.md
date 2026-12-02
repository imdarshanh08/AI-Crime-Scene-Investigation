# TRACE-AI user guide

TRACE-AI helps an investigator search, examine and organise CCTV, photo and audio evidence. It
proposes; you decide. Every AI result is a lead to check against the original recording. It never
identifies a person or decides guilt.

## 1. Start and select an investigation

1. Start the app (`TRACE_AI_INSTALLATION_GUIDE.md`) and open **Evidence upload**.
2. Choose an investigation in **Active Investigation Case**, or open a new one under **Open New
   Case** (title and case number).
3. Everything in INVESTIGATE shows and changes only the selected investigation. With none
   selected, pages show nothing and accept no uploads. The sidebar always shows the selected case.

## 2. Add evidence

- **Evidence upload** → CCTV recordings, photographs, audio. Each file is stored unchanged and
  fingerprinted (SHA-256) while it is written. Video goes into the forensic examination queue
  automatically.
- A file identical to one already in **this** case is reported as a duplicate. A file that exists
  in **another** case is refused, without revealing that case.
- A file that is not a readable video is refused and kept unchanged in `outputs/quarantine/`.
- **Written incident narratives** are saved per investigation and are labelled HYPOTHETICAL.

## 3. Check integrity (Digital Forensics)

- **Forensic integrity check**: 11 tests per video (hash, metadata, continuity, duplicates,
  timestamps, compression, combined indicators, audio, A/V sync, review frames, coverage). The
  result is *No anomaly detected*, *Potential tampering*, *High concern* or *Inconclusive*. An
  indicator is not proof of editing, and "no anomaly" does not prove authenticity.
- A hash mismatch is reported separately and quarantines the evidence until it is re-validated.
- **Chain of custody tab**: lists the case's custody events (gatekeeper states, examinations,
  quarantine). **Seal the custody record now** records a hash of all events so far. A later
  change to a sealed event then shows as *ALTERED*, and PDF reports print the latest seal. A seal
  is not a signature: keep exported reports elsewhere as the outside copy.
- Image forensics (EXIF, ELA, noise maps) and audio forensics are screening indicators only.
- **Investigative hypothesis lab**: write a scenario; TRACE-AI lists this case's observations
  and sounds that share its words. The score is keyword overlap: a lead, not evidence.
- **Document & artifact forensics**: there is no OCR. Type the text you read on the document;
  TRACE-AI extracts dates, times, amounts and codes from it. A reference code needs a prefix, a
  separator or digit, and at least one digit (for example `ID-8849`, `REF: 88AB12`).

## 4. Analyse

- **CCTV analysis**: YOLOv8n detection (80 COCO object classes only) with ByteTrack tracking.
  Detections and tracks are ESTIMATED; track numbers are anonymous.
- **FIND**: search a recording for an object class. It runs in the background, with progress and
  **Cancel**. A cancel that arrives after the search finished is reported as such, and the results
  are kept. Only COCO classes can be found; other words are refused or mapped to a proxy only if
  you allow it. **Search history** lists recent searches, including ones from before a restart:
  *INTERRUPTED* means the server stopped before the search finished, so run it again.
- **Audio analysis**: Whisper transcription with English translation. The page shows the model
  that will run; only *tiny* is installed. Add expected names or places under **Investigator
  vocabulary**: on synthetic tests this raised recognised terms from 3/11 to 10/11, but it can
  bias the transcript, so check against the audio. Word timings are listed per recording.
  **Search these transcripts** finds a word or phrase in the original text and the translation.
  **Mentions** lists dates, times, money amounts, phone numbers, reference codes and your
  vocabulary terms, with where each was heard, and which recordings mention the same thing. This
  is pattern matching, not name recognition: names and places appear only if you list them, and a
  shared mention is a lead to listen to, not a link.
  **Find speech regions** lists where speech is heard in the selected recording, and the
  silences, with Whisper's guess of the language of each part (none for parts under 1 s). It
  uses only the installed models, identifies no speaker, and must be checked by listening. For a CCTV
  recording's own sound, the panel also lists what the camera detected during each speech region
  (same file, same clock). That is a co-occurrence to check, not proof of who spoke.
- **FIND results → Send to an investigation**: registers the footage (hash-checked, not copied)
  and its sightings as Pending observations in the investigation you choose, with a custody event
  and a forensic examination. The same file is the same evidence whichever way it arrives.
- **FIND: Possible track continuations** lists fragments that may be one object seen with a gap
  (ESTIMATED; check the frames). **Skip unchanged frames** makes long, static recordings faster
  (about 2.5x on a 5-minute test clip); a small object visible for under a second can be missed.
- **GPU**: one long GPU job runs at a time. Others wait up to 2 minutes, then run on the CPU and
  say so (Settings → GPU sharing).
- **Background jobs** (Settings): this investigation's processing jobs, examinations still
  running and recent FIND searches. A job that a restart interrupted shows as FAILED or
  INTERRUPTED and can be run again; it no longer blocks the same work.

## 5. Connect and reconstruct

- **Evidence graph**: relationships between this case's evidence, with review status. The
  centrality tab explains each metric. Centrality is a position in the recorded relationships,
  not importance or involvement. **Suggest links to check** lists pairs that share neighbours.
  These are proposals only, never relationships until you record one. **List evidence with no
  relationships** shows items linked to nothing. **Saved views** stores the current scope,
  filters, time window, layout and focus item under a name, with a note. Saving the same name
  again adds a version, and **Restore this view** brings it back. A saved view never stores or
  changes evidence, and each investigation sees only its own views. The **Over time** tab counts
  timed evidence per recording in bins you choose and lists when each tracked entity was first
  and last seen. Each recording is on its own clock unless its start time is anchored.
- **Incident reconstruction**: ask questions of the evidence; review cross-camera and
  cross-modal proposals (only within this case; cross-case links are refused); build a 3D
  reconstruction from tracked detections (requires Blender), or a narrative/voice 3D scene
  (HYPOTHETICAL). Schematic geometry is not measured, and avatars are neutral mannequins. Without a
  mouse: Tab moves through the playback buttons, the view buttons, the category and layer chips
  and the event list (Enter or Space activates); with the 3D view focused, arrow keys pan.

- **Align a recording by its sound** (Settings, below the evidence sources): pick a reference
  recording (best with a verified start time) and another recording of the same scene. TRACE-AI
  measures the clock offset from sounds both contain and shows it with an uncertainty and a
  quality verdict. Only a *CLEAR* result is proposed as a start time, and only when you click
  **Use the proposed start time** is it saved and logged.

## 6. Review and report

- **Investigator review**: approve, reject or flag the selected investigation's AI findings, and
  see its audit trail. Your name is self-declared, not an authenticated identity. Approval never
  changes how an item is classified. The audit trail is an ordinary database table: it is not
  signed or tamper-evident.
- **Evidence repository → Original files**: pick one file of the case to see everything held for
  it: its SHA-256 at intake, whether it is still on disk, observations, examinations, chain of
  custody, jobs, derived files and audit entries. Read-only, available before any analysis.
- **Investigation reports**: PDF and CSV for the selected case. The audit section lists only
  entries that can be tied to this case's records and says it may be incomplete.

## 7. PROTECT (live security)

- Configure cameras (RTSP or simulation), zones and rules; alerts appear in the Alert Centre.
  Notifications are recorded locally only; nothing is sent outside the machine.
- Simulation acoustic alerts appear only for a measured sound impulse. The label (for example
  "glass break candidate") comes from fixed rules with no model confidence: listen before acting.
- **📥 Case** imports an alert snapshot into the selected investigation (disabled when none is
  selected). An alert already imported into another case cannot be moved.

## 8. What TRACE-AI does not do

No facial recognition, no person or speaker identification, no voice or text authorship
matching, no determination of guilt or intent, no external alerts or dispatch. FIND does not
recognise arbitrary objects outside the 80 COCO classes. SHOP mode is not active.
