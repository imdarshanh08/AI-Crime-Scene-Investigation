"""Test-case definitions for the TRACE-AI Complete Demonstration Library.

EXPECTED results here are written from the feature requirements (and, for the forensic jury cases, from the
expected_indicators recorded in each case manifest when the derivative was created). They are NOT copied from
observed output. Observed results live only in actual_results.json.
"""
from __future__ import annotations

import json
from pathlib import Path

JURY = Path.home() / "Desktop" / "TRACE_AI_FORENSICS_JURY_DEMO"


def _jury(cat: str, folder: str) -> dict:
    m = json.loads((JURY / cat / folder / "Manifest" / "case_manifest.json").read_text(encoding="utf-8"))
    return {
        "originals": [str(JURY / cat / folder / "Original_Evidence" / Path(m["original_file"]).name)],
        "derivatives": [{
            "path": str(JURY / cat / folder / "Altered_Evidence" / Path(m["altered_file"]).name),
            "derived_from": Path(m["original_file"]).name, "original_sha256": m.get("original_sha256", "—"),
            "alteration": m.get("alteration_details", "—"), "tool": "TRACE-AI Demo Lab builder (services/forensics/demo_lab.py)",
            "created": m.get("created_at", "—"), "reason": f"controlled {m.get('manipulation_type', '')} demonstration"}],
        "dataset": f"{m.get('dataset_source', '—')} — {m.get('license', '—')}",
        "indicators": ", ".join(m.get("expected_indicators", [])) or "—",
        "case_id": m.get("case_id", ""), "desc": m.get("description", ""),
    }


MOT = "{REPO}/datasets/realworld/mot16/videos"
CASES: list[dict] = []

# ---------------- FIND ----------------
CASES += [
    dict(id="FIND-TC01", slug="vehicle_search_MOT16-13", folder="01_FIND", feature="FIND", subfeature="HOME object search (vehicle)",
         title="Search for 'car' in street CCTV", originals=[f"{MOT}/MOT16-13.mp4"], dataset="MOT16 (CC BY-NC-SA 3.0)",
         purpose="Show natural-language object search, sightings timeline and last-seen time on genuine street CCTV.",
         how_to="FIND → HOME → upload `MOT16-13.mp4` (Gatekeeper check runs) → query `car` → Search. Review the sightings "
                "timeline, keyframes and graph; optionally Import to INVESTIGATE.",
         expected="Search completes with car sightings and keyframe crops; each sighting has a timestamp and track id "
                  "(ESTIMATED detections); last-visible appearance reported; no person identification.",
         limitations="Small/distant cars are missed at sample stride 5 (recall roughly halves vs stride 1)."),
    dict(id="FIND-TC02", slug="unsupported_query_refusal", folder="01_FIND", feature="FIND", subfeature="Query guard (KI-21)",
         title="Unsupported class 'sedan' is refused, not substituted", originals=[f"{MOT}/MOT16-13.mp4"], dataset="MOT16",
         purpose="Show that FIND does not silently replace an unsupported class with a fallback class.",
         how_to="FIND → HOME → same video → query `sedan` → Search.",
         expected="Search is refused with an unsupported-class message; no results fabricated from another class.",
         limitations="Synonym proxying exists only when explicitly opted in."),
    dict(id="FIND-TC03", slug="shop_mode_inactive", folder="01_FIND", feature="FIND", subfeature="SHOP mode",
         title="SHOP mode shown as inactive / coming soon", input_note="no media; UI state check", dataset="—",
         purpose="Confirm the unbuilt SHOP mode is not presented as working.",
         how_to="Open FIND and look at the HOME/SHOP selector.",
         expected="SHOP is disabled and labelled Coming Soon; no SHOP search can be started.", limitations="By design."),
]

# ---------------- INVESTIGATE ----------------
CASES += [
    dict(id="INV-TC01", slug="cctv_analysis_MOT16-09", folder="02_INVESTIGATE", feature="INVESTIGATE", subfeature="CCTV analysis",
         title="CCTV detection + tracking on a public square", originals=[f"{MOT}/MOT16-09.mp4"], dataset="MOT16",
         purpose="Upload → SHA-256 intake → YOLO + ByteTrack analysis → annotated video, keyframes, observations.",
         how_to="Create a case → Evidence upload → upload `MOT16-09.mp4` → CCTV analysis → Run.",
         expected="Source registered with SHA-256 and custody event; person observations with timestamps and track ids "
                  "classed ESTIMATED; annotated MP4 + keyframes produced; review status Pending.",
         limitations="Detections/tracks are algorithmic estimates; ID switches occur in crowds."),
    dict(id="INV-TC02", slug="evidence_check_optionC_mode3", folder="02_INVESTIGATE", feature="INVESTIGATE",
         subfeature="Evidence Check — Option C Mode 3 (original-recording comparison)",
         title="Original vs segment-removed VIRAT clip, and vs an unrelated recording",
         **{k: v for k, v in _jury("01_VIDEO_FORENSICS", "CASE_01_SEGMENT_REMOVAL").items() if k in ("originals", "derivatives", "dataset")},
         purpose="Show Mode 3 comparison against an actual original recording, and that an unrelated recording is "
                 "reported as not comparable rather than as tampering.",
         how_to="Case with both files registered (Evidence upload) → Forensic & CCTV Integrity Examinations → "
                "C · Source integrity → Mode 3 → submitted = segment_removed, original = VIRAT original → Run. "
                "Repeat with original = MOT16-09 (unrelated).",
         expected="Altered vs original: frames missing around 12–18 s reported as a discontinuity relative to the original "
                  "(a finding, not proof of intent). Unrelated original: INCONCLUSIVE — recordings do not appear to depict "
                  "the same footage. Mode 2 (profile) is a separate mode and is not used here.",
         limitations="Comparison quality depends on overlap; heavy re-encoding reduces frame-hash agreement."),
    dict(id="INV-TC03", slug="evidence_check_optionB_profile", folder="02_INVESTIGATE", feature="INVESTIGATE",
         subfeature="Evidence Check — Option B (export integrity vs profile)",
         title="Export check of a re-encoded clip against the original's registered metadata",
         **{k: v for k, v in _jury("01_VIDEO_FORENSICS", "CASE_03_REENCODING").items() if k in ("originals", "derivatives", "dataset")},
         purpose="Compare container/codec/resolution/fps/bitrate/GOP of an export against a registered source or an "
                 "investigator-supplied profile (labelled self-declared).",
         how_to="Register both → B · Export integrity → baseline = registered source (original) → Run; then baseline = "
                "profile JSON (self-declared) → Run.",
         expected="Option B compares export CHARACTERISTICS, not content. Registered original as baseline vs a same-settings "
                  "re-encode (MOT16-05 CRF 23: bitrate 1761 -> 1050 kbps = 1.68x, GOP 228-250 unchanged, fps equal): all properties "
                  "within the recorded thresholds (bitrate <=2x, GOP +-2, fps +-5%) -> NO SIGNIFICANT ANOMALY with both bitrates "
                  "shown; a profile differing beyond the thresholds lists per-field deviations; malformed profile JSON is rejected "
                  "with a validation error. (Expectation corrected 2026-12-06 from measured values: the earlier bitrate/GOP-deviation "
                  "expectation was wrong for this re-encode.)",
         limitations="Thresholds are heuristic; a legitimate re-export also deviates."),
    dict(id="INV-TC04", slug="evidence_check_optionA", folder="02_INVESTIGATE", feature="INVESTIGATE",
         subfeature="Evidence Check — Option A (broad forensic examination)", title="Six-workstation examination of a CCTV clip",
         originals=[f"{MOT}/MOT16-02.mp4"], dataset="MOT16",
         purpose="Show Option A protocols and that the 11-test examination is reused rather than duplicated.",
         how_to="Evidence upload → A · Forensic examination → select MOT16-02 → Run.",
         expected="Protocol status and forensic assessment shown separately; an existing completed examination for the "
                   "same hash is reused (no second exam); non-applicable workstations marked as such.",
         limitations="Assessment is one of four outcomes; NO SIGNIFICANT ANOMALY is not proof of authenticity."),
]

# ---------------- PROTECT ----------------
CASES += [
    dict(id="PRO-TC01", slug="zone_intrusion_simulation", folder="03_PROTECT", feature="PROTECT", subfeature="Zone rule + alerts (simulation)",
         title="Zone intrusion on recorded public-square footage", originals=[f"{MOT}/MOT16-09.mp4"], dataset="MOT16",
         purpose="RECORDED simulation: zone rule, alert centre lifecycle, local-only notifications.",
         how_to="PROTECT → Configure: zone + ZONE_INTRUSION rule → Monitor: RECORDED, upload MOT16-09 → sweep → Alerts.",
         expected="Alerts tagged [SIMULATION]; notifications LOGGED_LOCAL / SIMULATION_SANDBOX, never DELIVERED; "
                  "acknowledge/resolve recorded; alert importable to INVESTIGATE.",
         limitations="Physical RTSP cameras not tested; no external delivery by design (C2)."),
]

# ---------------- DIGITAL FORENSICS (jury cases, copied — the jury folder itself is untouched) ----------------
for n, (cat, folder, sub) in enumerate([
        ("01_VIDEO_FORENSICS", "CASE_01_SEGMENT_REMOVAL", "Video — segment removal"),
        ("01_VIDEO_FORENSICS", "CASE_02_FRAME_DUPLICATION", "Video — frame duplication"),
        ("01_VIDEO_FORENSICS", "CASE_03_REENCODING", "Video — re-encoding"),
        ("01_VIDEO_FORENSICS", "CASE_04_TIMESTAMP_MANIPULATION", "Video — timestamp manipulation"),
        ("02_AUDIO_FORENSICS", "CASE_05_AUDIO_REMOVAL", "Audio — muted segment"),
        ("02_AUDIO_FORENSICS", "CASE_06_AUDIO_SPLICE", "Audio — cross-source splice"),
        ("02_AUDIO_FORENSICS", "CASE_07_NOISE_MANIPULATION", "Audio — localized noise"),
        ("03_IMAGE_FORENSICS", "CASE_08_IMAGE_EDITING", "Image — region edit"),
        ("03_IMAGE_FORENSICS", "CASE_09_METADATA_MANIPULATION", "Image — EXIF spoofing"),
        ("04_MULTIMODAL_FORENSICS", "CASE_10_VIDEO_AUDIO_COMBINED", "Multimodal — A/V edit")], start=1):
    j = _jury(cat, folder)
    CASES.append(dict(
        id=f"DF-TC{n:02d}", slug=folder.split("_", 2)[2].lower(), folder="04_DIGITAL_FORENSICS", feature="Digital Forensics",
        subfeature=sub, title=j["desc"] or sub, originals=j["originals"], derivatives=j["derivatives"], dataset=j["dataset"],
        purpose="Original-vs-controlled-derivative forensic examination (Demo Lab case " + j["case_id"] + ").",
        how_to=f"Forensics Demo Lab → {cat} → {folder} → Import → Run / Refresh Comparison (or Evidence upload + Forensic "
               "integrity on each file).",
        expected=(("Negative control: original and benign re-encode both NO_ANOMALY; a changed hash alone is not "
                   "reported as tampering.") if j["indicators"] == "NO_ANOMALY" else
                  f"Original: NO_ANOMALY. Derivative: indicators {j['indicators']} raised. "
                  "Wording: findings are indicators, not proof of tampering."),
        limitations="Controlled derivatives are deliberately altered for demonstration; real covert edits may be subtler."))

# ---------------- EVIDENCE GRAPH ----------------
CASES.append(dict(
    id="GRF-TC01", slug="case_graph_MOT16-09", folder="05_EVIDENCE_GRAPH", feature="Evidence Graph", subfeature="Cytoscape graph + inspector",
    title="Evidence graph for an analysed CCTV case", originals=[f"{MOT}/MOT16-09.mp4"], dataset="MOT16",
    purpose="Graph of sources, observations, events and custody with epistemic class and review state on each element.",
    how_to="After INV-TC01, open Evidence graph; filter by review status; click a node to open its record.",
    expected="Graph renders (no blank iframe for large graphs); every node shows epistemic class and review status "
             "independently; dropped endpoints are reported; centrality is not presented as evidence.",
    limitations="Layout is illustrative; edges are relationships, not proof of association."))

# ---------------- AUDIO INTELLIGENCE ----------------
CASES += [
    dict(id="AUD-TC01", slug="transcription_librispeech", folder="06_AUDIO_INTELLIGENCE", feature="Audio Intelligence",
         subfeature="Faster-Whisper transcription", title="Transcribe 10 LibriSpeech utterances",
         originals=["{REPO}/datasets/realworld/librispeech/e2e/librispeech_121_121726_10utt.wav",
                    "{REPO}/datasets/realworld/librispeech/e2e/librispeech_121_121726_10utt.ref.txt"],
         dataset="LibriSpeech test-clean (CC BY 4.0)",
         purpose="Transcript with segment timestamps; compare against the reference text.",
         how_to="Evidence upload (audio) → Audio analysis → model base → Transcribe.",
         expected="Timestamped transcript close to the reference (low WER); no speaker identity assigned.",
         limitations="Read speech; noisy CCTV audio has much higher WER."),
    dict(id="AUD-TC02", slug="segment_comparison_splice", folder="06_AUDIO_INTELLIGENCE", feature="Audio Intelligence",
         subfeature="Alerted-segment waveform comparison", title="Compare duplicated/spliced segments (CASE06)",
         **{k: v for k, v in _jury("02_AUDIO_FORENSICS", "CASE_06_AUDIO_SPLICE").items() if k in ("originals", "derivatives", "dataset")},
         purpose="Side-by-side waveform + spectrogram of flagged segments on a shared time axis from real samples.",
         how_to="Register both files → Acoustic forensics → run integrity examination on the spliced file → Segment "
                "comparison: A = flagged duplicate [1.5–3.2 s], B = [15.5–17.2 s] (same recording); then A = spliced "
                "6–9 s vs B = original 6–9 s (another case source, not a trusted reference).",
         expected="Same-recording duplicate segments show identical sample counts/levels; the spliced region differs in "
                  "RMS from the original with a boundary marker near 6.0 s; normalisation off by default and labelled "
                  "when on; no claim of same/different speaker.",
         limitations="Level differences are not proof of editing; lossy sources are not sample-exact."),
    dict(id="AUD-TC03", slug="segment_comparison_muted", folder="06_AUDIO_INTELLIGENCE", feature="Audio Intelligence",
         subfeature="Alerted-segment waveform comparison (silence)", title="Muted segment vs original (CASE05)",
         **{k: v for k, v in _jury("02_AUDIO_FORENSICS", "CASE_05_AUDIO_REMOVAL").items() if k in ("originals", "derivatives", "dataset")},
         purpose="Digital-silence run visible in waveform and stats.",
         how_to="Acoustic forensics → Segment comparison: muted file [8.0–9.2 s] vs original same window.",
         expected="Digital-zero share ≈ 1.0 in the muted segment, ≈ 0 in the original; both at 16 kHz mono.",
         limitations="—"),
    dict(id="AUD-TC04", slug="segment_comparison_noise_44k", folder="06_AUDIO_INTELLIGENCE", feature="Audio Intelligence",
         subfeature="Alerted-segment comparison (44.1 kHz, sample-rate guard)", title="Localized noise (CASE07)",
         **{k: v for k, v in _jury("02_AUDIO_FORENSICS", "CASE_07_NOISE_MANIPULATION").items() if k in ("originals", "derivatives", "dataset")},
         purpose="Higher RMS in the noise window; sample-rate mismatch handling made explicit.",
         how_to="Segment comparison: noisy [1.6–3.4 s] vs original same window; then vs a 16 kHz file.",
         expected="RMS higher in the noisy window; comparing with a 16 kHz file refuses sample-wise difference unless "
                  "explicit resampling is chosen, which is recorded.",
         limitations="—"),
]

# ---------------- INCIDENT RECONSTRUCTION ----------------
_N1 = "A man entered the house, argued with the victim and hit him. He then left in a car parked outside."
CASES += [
    dict(id="R3D-TC01", slug="cctv_outdoor_crosswalk", folder="07_INCIDENT_RECONSTRUCTION", feature="Incident Reconstruction",
         subfeature="CCTV reconstruction (outdoor)", title="Outdoor crosswalk CCTV — the reported 'car in a home' failure",
         originals=[str(JURY / "04_MULTIMODAL_FORENSICS/CASE_10_VIDEO_AUDIO_COMBINED/Original_Evidence/Crosswalk_SJ_airport.webm")],
         dataset="Wikimedia Commons, CC BY-SA 4.0",
         purpose="Regression case for the semantic failure: outdoor road footage must not become an indoor room scene.",
         how_to="Case DEMO-DF-CASE10 → CCTV analysis → Incident reconstruction → Hybrid 3D, CCTV only → choose setting "
                "(suggested from detected classes) → Compile → play in viewer.",
         expected="Indoor 'Room' preset with vehicles is refused unless an explicit labelled override; outdoor setting "
                  "compiles; each vehicle follows its own track; the person is the only human avatar; the traffic light "
                  "is an object proxy; positions ESTIMATED; no collision animated.",
         limitations="No calibration → schematic, approximate geometry (labelled)."),
    dict(id="R3D-TC02", slug="narrative_hit_then_car", folder="07_INCIDENT_RECONSTRUCTION", feature="Incident Reconstruction",
         subfeature="Text narrative reconstruction", title="Narrative: assault indoors, departure by car outside",
         input_note=f"narrative text: \"{_N1}\"", dataset="—",
         purpose="Narrative-only scene is HYPOTHETICAL; vehicle mentioned as location/instrument is not animated indoors.",
         how_to=f"Incident reconstruction → Hybrid 3D → Text narrative: paste \"{_N1}\" → Parse → review entities.",
         expected="Two persons (actor, victim); 'hit' stored as a HYPOTHETICAL interaction, not animated; car recorded as a "
                  "vehicle mention with no motion inside the room; outdoor location flagged.",
         limitations="Rule-based parser; complex sentences may be ambiguous (listed as ambiguities)."),
    dict(id="R3D-TC03", slug="narrative_negation", folder="07_INCIDENT_RECONSTRUCTION", feature="Incident Reconstruction",
         subfeature="Text narrative — negation / substrings", title="'There was no car' and 'carried' do not create vehicles",
         input_note="narratives: 'There was no car. The suspect walked to the door.' / 'The suspect carried the bag and stood near the door.'",
         dataset="—", purpose="Guard against keyword false positives.",
         how_to="Parse both narratives in the Text narrative input.",
         expected="Zero vehicle entities in both; the suspect is a person.", limitations="—"),
    dict(id="R3D-TC04", slug="hybrid_contradiction", folder="07_INCIDENT_RECONSTRUCTION", feature="Incident Reconstruction",
         subfeature="Hybrid reconstruction — contradictions", title="Outdoor CCTV + indoor narrative",
         input_note="CASE10 CCTV events + narrative N1", dataset="Wikimedia Commons, CC BY-SA 4.0",
         purpose="Hybrid merge must surface conflicts instead of silently merging.",
         how_to="Hybrid 3D with CCTV source and the N1 narrative → Correlate.",
         expected="Conflicts listed: SCENE_SETTING (indoor narrative vs outdoor CCTV), TIME_BASIS_UNSYNCHRONISED (narrative "
                  "clock not anchored); narrative elements stay HYPOTHETICAL; no collision event created.",
         limitations="Narrative times are approximate unless anchored."),
]

# ---------------- INTEGRATION ----------------
CASES.append(dict(
    id="INT-TC01", slug="upload_forensics_analysis_graph_report", folder="08_INTEGRATION_SCENARIOS", feature="Integration",
    subfeature="CCTV upload → forensics → analysis → graph → report", title="End-to-end investigation of MOT16-09",
    originals=[f"{MOT}/MOT16-09.mp4"], dataset="MOT16",
    purpose="One case through intake, forensic exam, detection/tracking, evidence graph, review and PDF report.",
    how_to="Create case → upload → Forensic integrity → CCTV analysis → Evidence graph → Review (self-declared reviewer "
           "name) → Reports → Generate PDF.",
    expected="Same SHA-256 throughout; custody events for each step; review status changes do not change epistemic "
             "class; PDF report generated with custody seal.",
    limitations="Single-user demo; reviewer name is self-declared, not authenticated."))

FEATURES = [
    ("F-01..F-07", "FIND", "HOME search, query guard, tracking, sightings, import", "01_FIND"),
    ("I-01..I-03", "INVESTIGATE", "Upload/Gatekeeper, Evidence Check A/B/C, CCTV analysis", "02_INVESTIGATE"),
    ("I-05..I-08", "INVESTIGATE", "Video/image/audio forensic integrity", "04_DIGITAL_FORENSICS"),
    ("I-08..I-10", "INVESTIGATE", "Audio intelligence, acoustic forensics, segment comparison", "06_AUDIO_INTELLIGENCE"),
    ("I-14", "INVESTIGATE", "Evidence graph", "05_EVIDENCE_GRAPH"),
    ("I-16", "INVESTIGATE", "Incident reconstruction (CCTV/Text/Voice/Hybrid)", "07_INCIDENT_RECONSTRUCTION"),
    ("I-17", "INVESTIGATE", "Review, custody, reports", "08_INTEGRATION_SCENARIOS"),
    ("P-01..P-05", "PROTECT", "Recorded simulation, rules, alerts, local notifications, import", "03_PROTECT"),
]

DATASETS = [
    dict(name="MOT16", used="FIND, INVESTIGATE, PROTECT, graph, DF-TC02..04", source="motchallenge.net/data/MOT16",
         license="CC BY-NC-SA 3.0 (non-commercial)", attribution="Milan et al., MOT16 benchmark, 2016", format="MP4 (converted from image sequences)"),
    dict(name="VIRAT Release 2.0", used="DF-TC01, INV-TC02", source="data.kitware.com (VIRAT collection)",
         license="VIRAT public academic release", attribution="Kitware / DARPA VIRAT", format="MP4 H.264 1280x720"),
    dict(name="AMI Meeting Corpus (SDM)", used="DF-TC05/06, AUD-TC02/03", source="groups.inf.ed.ac.uk/ami/corpus",
         license="CC BY 4.0", attribution="Univ. of Edinburgh / Idiap, AMI corpus", format="WAV 16 kHz mono"),
    dict(name="LibriSpeech test-clean", used="AUD-TC01, DF-TC06 donor", source="openslr.org/12", license="CC BY 4.0",
         attribution="Panayotov et al., 2015", format="FLAC/WAV 16 kHz"),
    dict(name="ESC-50", used="DF-TC07, AUD-TC04", source="github.com/karolpiczak/ESC-50", license="CC BY-NC 3.0",
         attribution="K. J. Piczak, ESC-50, 2015", format="WAV 44.1 kHz mono"),
    dict(name="Exif samples (Reconyx HC500)", used="DF-TC08", source="github.com/ianare/exif-samples",
         license="sample corpus (see repository)", attribution="ianare/exif-samples", format="JPEG"),
    dict(name="Wikimedia Commons photo / video", used="DF-TC09, DF-TC10, R3D-TC01/04",
         source="commons.wikimedia.org", license="CC BY 4.0 / CC BY-SA 4.0", attribution="see jury SOURCES_AND_LICENCES.md",
         format="JPEG; WebM VP9 + Opus"),
]

LIMITATIONS = [
    "Detections, tracks and trajectories are ESTIMATED; only original pixels/samples are OBSERVED.",
    "Controlled derivatives are deliberately altered; they demonstrate detection, not real-world tampering prevalence.",
    "A forensic mismatch is an indicator, not proof of tampering; no anomaly is not proof of authenticity.",
    "3D scenes without calibration are schematic; narrative/voice elements are HYPOTHETICAL.",
    "PROTECT notifications are local-only; physical RTSP cameras were not tested.",
    "No facial recognition, person identification or speaker identification is performed.",
    "Reviewer names are self-declared (single-user demo), not authenticated identities.",
    "MOT16 and ESC-50 are non-commercial licences: academic demonstration use only.",
]

PRESENTATION = """# Jury presentation guide (≈15 minutes)

1. **Case & intake (2 min)** — INT-TC01: create case, upload MOT16-09, show SHA-256 + custody event.
2. **Digital forensics (3 min)** — DF-TC01 (segment removal) and DF-TC06 (audio splice): original vs derivative,
   indicators raised, wording "indicator, not proof".
3. **Evidence Check (2 min)** — INV-TC02: Option C Mode 3 vs real original, then vs unrelated recording → INCONCLUSIVE.
4. **Audio comparison (2 min)** — AUD-TC02: side-by-side waveform of the flagged duplicate segments.
5. **FIND (2 min)** — FIND-TC01 search 'car'; FIND-TC02 'sedan' refused.
6. **PROTECT (2 min)** — PRO-TC01 simulation alert, local-only notification.
7. **Graph & 3D (2 min)** — GRF-TC01 graph; R3D-TC01 outdoor scene with ESTIMATED tracks; R3D-TC02 narrative shown as
   HYPOTHETICAL with no animated assault.

Before the session: run `tools/demo_library/build_demo_library.py` to re-verify hashes; open each TEST_CASE_MANIFEST.md
for exact steps. Only present cases whose status is PASS or PARTIAL (state the limitation).
"""
