"""CSEV — CCTV Sovereign Evidence Vault: flagship ANTI-CRIME innovation (Future Vision content only).

FUTURE PROPOSAL / RESEARCH AND DEVELOPMENT CAPABILITY. Nothing here is implemented in TRACE-AI: there is no cloud
storage, no continuous camera upload, no owner-controlled key management and no anti-deletion engine. Vendor products
are research candidates; no vendor guarantee is stated. (UI wording note: this file avoids the words the project's
claims test reserves for implemented guarantees.)
"""
from __future__ import annotations

from typing import Dict, List

from ui.future_vision.model import innovation, wf

NAME = "CSEV — CCTV Sovereign Evidence Vault"
HIERARCHY = ("TRACE-AI SENTINEL → ANTI-CRIME → CCTV Evidence Persistence & Anti-Deletion Intelligence → "
             "CSEV — CCTV Sovereign Evidence Vault")
PRINCIPLE = "Deleting a local recording should not mean destroying the evidence."
VISION = "Every authorised recording deserves independent protection. Every attempt to erase its history should leave a detectable trace."
PROBLEM = ("Criminals may believe that deleting footage from a memory card, pen drive, DVR or NVR destroys the evidence — "
           "and today it often does, because the local recorder is the only copy. CSEV proposes to remove that single point "
           "of failure: recordings are put under encryption at an authorised gateway, continuously preserved in independently "
           "controlled cloud storage under retention locks, organised into verifiable one-hour evidence packages, and "
           "released only through an owner-authorised, audited process. Unauthorised deletion, alteration, interruption and "
           "attempted destruction become detectable wherever independent preservation and audit records exist.")
SCOPE_NOTE = ("FUTURE PROPOSAL / RESEARCH AND DEVELOPMENT CAPABILITY — not implemented in TRACE-AI. No cloud service, "
              "credentials, uploads or camera connections exist for CSEV; everything below is design intent to be researched, "
              "costed, legally reviewed and validated.")
ENCRYPTION_VS_DELETION = [
    ("Encryption (CSEV-01)", "Protects CONFIDENTIALITY: stored files are unreadable without authorised keys. Encryption "
                             "alone does not stop anyone from deleting the stored files."),
    ("Retention lock / WORM + independent administration (CSEV-02, CSEV-05)",
     "Protects AVAILABILITY against deletion within the retention period: object-lock style storage and separately "
     "administered accounts make deletion or retention changes refused or detectable."),
    ("Hashes, signatures and continuity chains (CSEV-03, CSEV-04)", "Protect INTEGRITY: any change to a preserved package "
                                                                    "becomes detectable. They do not prevent the change."),
]

ARCHITECTURE = wf(
    "I: CCTV cameras / NVR (registered, authorised installation)",
    "S: Authenticated recording gateway (no camera exposed to the public internet)",
    "S: Encryption and camera identity (per-source cryptographic identity, scoped keys)",
    "S: Continuous micro-segment transmission (mutual TLS, acknowledgement, retry, sequence numbers)",
    "S: CSEV cloud evidence vault (independently controlled storage)",
    "S: One-hour evidence packaging (verified chunks grouped per camera-hour)",
    "S: Hashing + signatures + continuity verification (hash chain, signed manifest, trusted timestamp)",
    "S: Retention-locked independent preservation (WORM / object lock, independent replica)",
    "S: Anti-deletion & tamper intelligence (correlates local events, ingestion records and acknowledgements)",
    "H: Owner-controlled access authorisation (designated owner authority with dual control)",
    "H: Authorised investigator retrieval (approved time range only)",
    "O: TRACE-AI INVESTIGATE + Digital Forensics (verification, comparison, case evidence, audit)",
)
PARALLEL_NOTE = ("Verification runs alongside recording and upload: chunks are acknowledged and hashed as they arrive, "
                 "continuity is checked continuously, and forensic examination can work on sealed hours while the current "
                 "hour is still being transmitted.")

UPLOAD_STATUSES = [
    ("Connected", "Gateway and camera authenticated; no recording issue"),
    ("Recording", "Camera producing footage"),
    ("Uploading", "Micro-segments in transit"),
    ("Successfully preserved", "Chunk/package acknowledged by the vault and verified"),
    ("Upload delayed", "Acknowledgements slower than the configured threshold"),
    ("Internet disconnected", "Gateway cannot reach the vault"),
    ("Local buffer active", "Chunks queued in the encryption-protected local buffer; NOT yet preserved off-site"),
    ("Missing recording segment", "Expected sequence number absent — shown as missing/unverified, not as tampering"),
    ("Upload recovery in progress", "Queued chunks resuming after reconnection"),
    ("Preservation failed", "Chunks could not be preserved; the interval is reported, never hidden"),
]

# Illustrative one-hour timeline (Camera 17). 60 one-minute cells per hour; states: P preserved, R recovered from the
# local buffer after reconnection, M missing/unverified, U uploading, F future (not yet recorded).
TIMELINE = [
    ("09:00–10:00", "P" * 60, "Sealed · 60/60 minutes preserved · hash + signed manifest · linked to previous and next"),
    ("10:00–11:00", "P" * 60, "Sealed · incident at 10:35 lies inside this package · available for approved retrieval"),
    ("11:00–12:00", "P" * 41 + "RRR" + "P" * 16,
     "Sealed after recovery · 11:41–11:44 sent late from the local buffer after a network outage · gap and recovery recorded"),
    ("12:00–13:00", "P" * 34 + "MMM" + "U" * 9 + "F" * 14,
     "In progress · NOT sealed · 12:34–12:37 missing/unverified · 12:37–12:46 uploading · package seals only when complete"),
]
TIMELINE_LEGEND = [("P", "Preserved (acknowledged + verified)"), ("R", "Recovered from local buffer (late, verified)"),
                   ("M", "Missing / unverified (not labelled tampering)"), ("U", "Uploading (not yet preserved)"),
                   ("F", "Not yet recorded")]

AUTHORITY = [
    ("1", "Organisation CEO / designated owner authority", "Primary access authority; approves policy and releases"),
    ("2", "Authorised secondary custodian", "Co-approver (dual control); recovery and succession without the CEO alone"),
    ("3", "Approved security administrator", "Restricted operational privileges: health, retention requests — no decryption by default"),
    ("4", "Investigator with approved evidence access", "Only the approved cameras and time ranges of a specific request"),
    ("5", "Ordinary CCTV operator", "No automatic access to protected cloud originals"),
]
AUTHORITY_RULES = [
    "The CEO must not be the only possible recovery authority: multiple authorised custodians and dual-control approval",
    "No single compromised account can expose the organisation's recordings (scoped keys, approvals, session limits)",
    "Secure succession and ownership-transfer procedures",
    "Governed emergency/legal access with independent approval and complete audit records",
    "The cloud provider does not automatically receive the ability to decrypt customer footage (customer-held keys)",
    "Ordinary owner access is distinct from legally authorised investigative access",
]

COMPONENTS: List[Dict] = [
    innovation(
        id="CSEV-01", name="CSEV-01 · Sovereign Encryption & Owner-Controlled Access", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-01", status="Future proposal", also=["Research candidate"],
        purpose="Encrypt every recording before it enters preservation storage and keep decryption under the organisation's "
                "own authority, so stored footage is unreadable to unauthorised users, storage operators and anyone who "
                "merely obtains the storage files.",
        environments=["Organisations owning CCTV infrastructure", "Warehouses, campuses, societies, retail",
                      "Authorised recording gateways"],
        intelligence=["Encryption at the authorised camera gateway or trusted recording gateway",
                      "Unique cryptographic identities for cameras and recording sources",
                      "Secure key management with per-segment keys or scoped key hierarchies",
                      "Encrypt in transit and at rest in the cloud", "Authenticated decryption only through the evidence-access workflow",
                      "Role-based permissions, multi-factor authentication, session expiry and revocation",
                      "Access logging", "Key rotation and controlled recovery"],
        workflow=wf("I: Camera/source registered with its own cryptographic identity",
                    "S: Gateway encrypts each chunk with a scoped data key; data keys wrapped by customer-held keys (KMS/HSM)",
                    "S: Only ciphertext and signed metadata leave the premises",
                    "I: An authorised person requests access (MFA, role, purpose)",
                    "H: Owner authority and a second custodian approve (dual control)",
                    "S: Keys for only the approved scope are released for a time-limited session",
                    "O: Every key use, approval and session is logged; sessions expire or are revoked"),
        technologies=["Authenticated encryption (e.g. AES-256-GCM or an appropriately selected design)",
                      "Customer-managed keys in KMS or HSM", "Envelope encryption and key hierarchies", "Mutual TLS",
                      "MFA and role-based access control"],
        benefit="Stolen storage files or a curious storage operator reveal nothing; access follows the owner's authority.",
        safeguards=["Encryption protects confidentiality only — it does not prevent deletion (see retention locks)",
                    "Key loss can make footage unrecoverable: controlled, multi-custodian recovery is mandatory",
                    "The provider must not hold decryption ability by default", "Key rotation must not orphan old packages"],
        metrics=["Unauthorised-decryption attempts blocked", "Key-recovery drill success", "Approval latency",
                 "Session revocation time", "Access-log completeness"],
        extra_sections=[("Owner authority hierarchy (proposed)", [f"{a}. {b} — {c}" for a, b, c in AUTHORITY]),
                        ("Authority rules", AUTHORITY_RULES)],
        keywords="csev encryption keys kms hsm owner ceo custodian access mfa",
    ),
    innovation(
        id="CSEV-02", name="CSEV-02 · Continuous Cloud Evidence Replication", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-02", status="Future proposal", also=["Research candidate"],
        purpose="The central operating principle: every connected, authorised camera continuously transmits its recording to "
                "independent cloud preservation, removing dependence on memory cards, pen drives and local DVR/NVR storage as "
                "the sole repository of evidence.",
        environments=["Multi-camera sites with reliable internet", "Sites with intermittent connectivity (local buffer)"],
        intelligence=["Continuous upload of encryption-protected chunks; near-real-time transmission",
                      "Configurable upload chunk size", "Secure authenticated camera gateway", "Independent cloud storage",
                      "Upload acknowledgement, retry and recovery", "Recording sequence verification",
                      "Upload completion status; storage redundancy; retention management",
                      "Camera-by-camera upload monitoring",
                      "Offline behaviour: encryption-protected local buffer, queued chunks, automatic resume, every gap recorded",
                      "Never display complete cloud preservation while chunks are missing"],
        workflow=wf("I: Camera streams to the authenticated gateway (cameras never exposed to the public internet)",
                    "S: Gateway cuts, encrypts and numbers micro-segments",
                    "S: Transmit over mutual TLS; vault acknowledges each chunk",
                    "S: On outage: buffer locally, mark 'Local buffer active', record the unpreserved interval",
                    "S: On reconnection: resume, verify sequence, mark recovered or missing",
                    "H: Operator reviews per-camera status and any gap alert",
                    "O: Status per camera: preserved, delayed, missing or failed — reported truthfully"),
        technologies=["Secure camera gateway", "Mutual TLS", "Chunked resumable upload with acknowledgements",
                      "Independent cloud replication"],
        benefit="Footage recorded before an incident survives local deletion, theft or destruction once it is acknowledged.",
        safeguards=["Requires reliable connectivity: footage not yet uploaded is NOT preserved off-site",
                    "Gaps are shown as gaps, never hidden", "No camera is exposed directly to the internet",
                    "Bandwidth and storage cost are significant (see planning)"],
        metrics=["Preservation lag (record → acknowledged)", "Gap detection rate", "Recovery success after outages",
                 "False 'preserved' states (must be zero)", "Per-camera uptime"],
        extra_sections=[("Per-camera status vocabulary", [f"{a} — {b}" for a, b in UPLOAD_STATUSES])],
        keywords="csev cloud upload replication continuous buffer offline gateway",
    ),
    innovation(
        id="CSEV-03", name="CSEV-03 · One-Hour Evidence Segmentation", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-03", status="Future proposal", also=["Research candidate"],
        purpose="Organise every recording into fixed one-hour evidence packages per camera — without waiting an hour to "
                "upload: small chunks are transmitted continuously (Layer A) and grouped into a signed one-hour package once "
                "the hour is verified complete (Layer B).",
        environments=["Every CSEV camera", "Example: Camera 17 — 09:00–10:00, 10:00–11:00, 11:00–12:00, 12:00–13:00 …"],
        intelligence=["Layer A — continuous micro-segment transmission every few seconds (configurable), receipt verified, "
                      "sequence and timestamps preserved, automatic retry",
                      "Layer B — one-hour evidence package: verified chunks grouped, signed manifest, cryptographic hash, "
                      "linked to previous and next packages, completeness confirmed",
                      "Package contents: original video and audio streams; camera ID, identity and source provenance; start, "
                      "end and duration; hash; signed manifest; previous/next references; upload timestamp; preservation "
                      "acknowledgement; integrity status; continuity information; missing-frame/chunk indicators",
                      "A package is an evidence record, not a freely editable video"],
        workflow=wf("I: Recording starts for the hour (e.g. Camera 17, 10:00)",
                    "S: Layer A — micro-segments put under encryption and transmitted every few seconds; each acknowledged",
                    "S: Layer A — sequence numbers and timestamps verified as chunks arrive",
                    "S: At 11:00, Layer B — group the hour's verified chunks; detect any missing chunk",
                    "S: Layer B — compute the package hash, sign the manifest, link to 09:00–10:00 and 11:00–12:00",
                    "H: Incomplete hours are flagged for review, not silently sealed",
                    "O: Package sealed with integrity status; available to authorised retrieval"),
        technologies=["Chunked transport (Layer A)", "SHA-256 or an appropriately selected modern hash",
                      "Digital signatures and trusted timestamping", "Manifest schema with previous/next links"],
        benefit="Fixed hours make retrieval and verification simple, while continuous chunks minimise potential loss.",
        safeguards=["No container (MP4, MKV or other) is inherently impossible to trim or modify",
                    "The objective is detectability: independent originals, cryptographic verification, signatures, "
                    "continuity records and forensic examination",
                    "An unsealed or incomplete hour is labelled as such"],
        metrics=["Chunk-to-acknowledgement latency", "Sealed-package completeness", "Manifest verification success",
                 "Missing-chunk detection accuracy"],
        keywords="csev one hour segmentation package micro segment manifest layer",
    ),
    innovation(
        id="CSEV-04", name="CSEV-04 · Cryptographic Recording Continuity", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-04", status="Future proposal", also=["Research candidate"],
        purpose="Link every recording segment to its neighbours so missing, deleted, reordered, duplicated or altered "
                "segments become detectable.",
        environments=["All preserved CSEV recordings"],
        intelligence=["Cryptographic hash chaining", "Signed recording manifests", "Trusted timestamping",
                      "Segment sequence numbering", "Camera identity verification", "Recording continuity verification",
                      "Independent upload acknowledgements", "Tamper-evident audit history",
                      "Detects: missing, deleted, reordered or duplicated segments; unexpected interruptions; timestamp "
                      "inconsistencies; altered manifests; upload discontinuities; unusual gaps"],
        workflow=wf("I: Each chunk/package carries sequence number, camera identity and timestamp",
                    "S: Hash of each segment includes the previous segment's hash (chain)",
                    "S: Manifests signed; trusted timestamp obtained",
                    "S: Continuity checker compares the chain with independent acknowledgements",
                    "O: Breaks reported as missing / reordered / duplicated / altered / unverified",
                    "H: Reviewer examines each break and its context"),
        technologies=["Hash chains", "Digital signatures", "Trusted timestamping (e.g. RFC 3161-style services)",
                      "Append-only audit log"],
        benefit="Every successfully preserved recording carries verifiable integrity information.",
        safeguards=["A missing segment is shown as missing or unverified, never automatically as criminal tampering",
                    "Detectability depends on keys and timestamps remaining trustworthy"],
        metrics=["Detection rate of injected deletions/reorderings/duplicates in tests", "False break rate",
                 "Verification time per package"],
        keywords="csev hash chain continuity signature timestamp sequence",
    ),
    innovation(
        id="CSEV-05", name="CSEV-05 · Anti-Deletion & Recording Tamper Intelligence", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-05", status="Future proposal", also=["Research candidate"],
        purpose="Detect and investigate attempts to destroy, conceal or manipulate CCTV evidence by correlating local camera "
                "events, cloud ingestion records, independent preservation acknowledgements and forensic observations.",
        environments=["Local DVR/NVR, cameras and gateways", "The CSEV vault and its administration plane"],
        intelligence=["1 local DVR/NVR footage deleted", "2 memory card removed", "3 storage device destroyed",
                      "4 camera disconnected", "5 recording intentionally stopped", "6 previous footage overwritten",
                      "7 local video trimmed", "8 video recompressed or re-encoded", "9 frames removed",
                      "10 frames inserted", "11 frames duplicated", "12 frames reordered", "13 recording timestamps altered",
                      "14 cloud upload interrupted", "15 cloud retention settings changed", "16 attempted cloud deletion",
                      "17 unauthorised access attempts", "18 encryption-key compromise attempts"],
        workflow=wf("I: Local device events, gateway health, ingestion records and admin-plane audit events",
                    "S: Correlate against preserved chunks, acknowledgements and continuity chains",
                    "S: Classify each event: confirmed system event / detected technical anomaly / suspected interference / inconclusive",
                    "O: Alert the owner authority with evidence and uncertainty",
                    "H: Authorised reviewer investigates; may open a TRACE-AI case",
                    "O: Outcome and evidence preserved in the audit history"),
        technologies=["Event correlation engine", "Admin-plane audit logs", "Retention-lock event monitoring",
                      "TRACE-AI forensic checks"],
        benefit="Attempts to erase or alter recordings leave correlated, reviewable traces.",
        safeguards=["Not every interruption is a criminal act (power cuts, faults, maintenance)",
                    "No automatic accusation of a person based on recording gaps",
                    "No automatic external law-enforcement dispatch"],
        metrics=["Detection rate per scenario in controlled tests", "False suspicion rate", "Time to alert",
                 "Classification agreement with reviewers"],
        extra_sections=[("Four-way classification", [
            "Confirmed system event — recorded by an independent system (e.g. vault refused a deletion)",
            "Detected technical anomaly — measurable irregularity without established cause",
            "Suspected interference — pattern consistent with deliberate action; needs investigation",
            "Inconclusive — evidence insufficient for any conclusion"])],
        keywords="csev anti deletion tamper dvr nvr memory card overwrite trim cloud deletion",
    ),
    innovation(
        id="CSEV-06", name="CSEV-06 · Advanced Digital Forensic Verification", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-06", status="Future proposal", also=["Research candidate"],
        purpose="Connect CSEV packages to the existing TRACE-AI Digital Forensics 2.0 foundation — reusing its six "
                "workstations, not replacing or duplicating them — and add comparison examinations where justified.",
        environments=["TRACE-AI INVESTIGATE", "Digital Forensics 2.0 workstations", "Authorised forensic laboratories"],
        intelligence=["Original-versus-submitted-footage comparison", "SHA-256 and signed-manifest verification",
                      "Segment-level comparison", "Frame-level perceptual fingerprinting",
                      "Frame insertion/deletion, duplication and reordering analysis", "GOP and compression analysis",
                      "Timestamp and PTS discontinuity examination", "Audio/video synchronisation checks",
                      "Recording continuity and missing-segment identification", "Re-encoding and trimming indicators",
                      "Source metadata comparison"],
        workflow=wf("I: Preserved original one-hour package (cloud) and a submitted version (separate evidence item)",
                    "S: Compare hashes and verify signed manifests",
                    "S: Align matching frames with perceptual fingerprints where possible",
                    "S: Identify missing intervals, duplicated or reordered sections where detectable",
                    "S: Examine compression and timestamp differences",
                    "H: Examiner interprets findings and limitations",
                    "O: Forensic comparison report; both versions and full examination history preserved"),
        technologies=["Existing TRACE-AI forensic tests (SHA-256, PTS/DTS, GOP, frame continuity)", "FFmpeg/FFprobe and PyAV",
                      "Perceptual frame hashing", "Signature verification"],
        benefit="A trimmed or altered copy can be compared against an independently preserved original.",
        safeguards=["A hash mismatch proves two bitstreams differ, not that the submission was maliciously altered",
                    "Re-encoding naturally changes hashes",
                    "Perceptual matching is not guaranteed to identify every modification",
                    "Without an independent original or trusted reference, conclusions stay limited",
                    "Forensic results are technical findings, not automatic decisions on whether evidence is accepted in court"],
        metrics=["Detection of injected trims/insertions/reorders on test sets", "Alignment accuracy",
                 "False-difference rate on benign re-encodes", "Report reproducibility"],
        extra_sections=[("Example — trimmed submission", [
            "An employee downloads the original 10:00–11:00 package and submits a trimmed 12-minute version",
            "CSEV preserves the cloud original and acquires the submission as a separate evidence item",
            "Hashes and manifests are compared; matching frames are aligned; missing intervals are identified",
            "Duplicated/reordered sections, compression and timestamp differences are examined where detectable",
            "A forensic comparison report is generated; both versions and the examination history are preserved"])],
        keywords="csev forensic comparison trimmed submitted original perceptual hash",
    ),
    innovation(
        id="CSEV-07", name="CSEV-07 · Investigator Evidence Retrieval & Secure Release", part="anti_crime", group=NAME,
        hierarchy=HIERARCHY + " → CSEV-07", status="Future proposal",
        purpose="Let an investigator obtain exactly the evidence needed — never unrestricted access to the organisation's "
                "CCTV network — through an authenticated, owner-approved, audited release into an authorised INVESTIGATE case.",
        environments=["TRACE-AI INVESTIGATE case workspaces", "Organisation custodians"],
        intelligence=["Example: warehouse incident at 10:35 — request Camera 17, 10:00–11:00, incident reference and reason",
                      "Surrounding one-hour packages added when context requires and approval covers them",
                      "Only the approved time range is decrypted; the original stays preserved under encryption",
                      "Controlled derivative/export with hashes, signatures and provenance",
                      "Access and export entered into the audit ledger"],
        workflow=wf("I: Investigator submits an authenticated evidence request (camera, range, incident ref, reason)",
                    "S: The organisation's designated custodian receives the request",
                    "H: Required approvals are obtained (owner authority + second custodian)",
                    "S: CSEV verifies the package and its preservation history",
                    "S: Only the approved range is decrypted; the original remains preserved",
                    "S: A controlled derivative/export is generated with hashes, signatures and provenance",
                    "O: Access and export recorded in the audit ledger",
                    "O: Evidence appears in the authorised INVESTIGATE case workspace (enters TRACE-AI intake and custody)"),
        technologies=["Request/approval workflow", "Scoped key release", "Signed export manifests",
                      "TRACE-AI intake, Gatekeeper and chain of custody"],
        benefit="Investigators receive verifiable evidence quickly while the owner keeps control of everything else.",
        safeguards=["Least privilege: approved cameras and time ranges only", "Purpose limitation and full audit",
                    "Legally authorised investigative access follows a governed, independently approved process"],
        metrics=["Request-to-release time", "Scope violations (must be zero)", "Export verification success",
                 "Audit completeness"],
        keywords="csev investigator retrieval release request approval export investigate",
    ),
]

FLAGSHIP = innovation(
    id="CSEV", name=NAME, part="anti_crime", group="CCTV Evidence Persistence & Anti-Deletion Intelligence",
    hierarchy=HIERARCHY, status="Future proposal", also=["Research candidate"],
    purpose=PROBLEM,
    environments=["Warehouses and enterprises", "Retail and commercial premises", "Residential societies and campuses",
                  "Any organisation owning authorised CCTV infrastructure"],
    intelligence=[c["name"] for c in COMPONENTS],
    workflow=ARCHITECTURE,
    technologies=["Object-lock / WORM cloud storage", "Customer-managed keys (KMS/HSM)", "Mutual TLS gateways",
                  "Authenticated encryption", "Hash chains, signatures, trusted timestamps", "FFmpeg/FFprobe and PyAV"],
    benefit="Local deletion does not erase independently preserved recordings; local storage destruction does not destroy "
            "cloud-preserved evidence; preserved recordings carry verifiable integrity information; manipulation attempts "
            "can be investigated; only authorised people decrypt; investigators receive evidence through a controlled, "
            "auditable process.",
    safeguards=["Not implemented: no cloud, uploads, credentials or camera connections exist for CSEV",
                "Footage not yet uploaded is not preserved off-site", "No container format is inherently untamperable",
                "Gaps are never automatically treated as crimes", "Significant storage, bandwidth and cost"],
    metrics=["Preservation lag and completeness", "Gap and tamper detection in controlled tests", "False suspicion rate",
             "Key-recovery drills", "Release scope violations", "Cost per camera-month"],
    keywords="csev cctv sovereign evidence vault cloud deletion anti-deletion preservation",
)

SCENARIOS = [
    ("Scenario A — Local CCTV Deletion",
     "A criminal accesses a warehouse DVR and deletes the local recording.",
     wf("I: Footage recorded on the DVR and streamed through the gateway",
        "S: Micro-segments acknowledged by the vault; the hour is sealed under a retention lock",
        "I: Local recording deleted on the DVR",
        "S: Gateway/DVR event and the sudden local loss are correlated with intact preserved packages",
        "O: Owner alerted: 'local deletion detected; preserved original available'",
        "H: Owner authority approves retrieval for the incident hours",
        "O: Preserved original released to the case, subject to retention and access policy")),
    ("Scenario B — Camera Destruction",
     "A camera is physically destroyed after recording an incident.",
     wf("I: Incident recorded; chunks transmitted continuously",
        "S: Everything acknowledged before destruction stays preserved",
        "I: Camera stops; gateway reports camera disconnected",
        "S: Interval after the last acknowledged chunk marked 'not recorded / not preserved'",
        "O: Alert with the exact last preserved timestamp",
        "H: Reviewer inspects the final preserved footage and the outage record")),
    ("Scenario C — Footage Trimming",
     "An employee submits a shortened video to investigators.",
     wf("I: Submitted 12-minute file acquired as a separate evidence item",
        "S: Hash/manifest comparison with the preserved one-hour package",
        "S: Frame alignment and missing-interval identification",
        "S: Compression and timestamp differences examined",
        "H: Examiner interprets findings with stated limitations",
        "O: Comparison report; both versions preserved")),
    ("Scenario D — Internet Disconnection",
     "Someone disconnects the internet, or an accidental network failure occurs.",
     wf("I: Gateway loses connectivity",
        "S: Encryption-protected local buffer activates; chunks queued; the unpreserved interval is recorded",
        "O: Alert: 'Internet disconnected — footage since 12:34 NOT yet preserved off-site'",
        "S: Automatic retry; on reconnection queued chunks upload and are verified",
        "S: Intervals recovered are marked recovered; anything lost is marked missing/unverified",
        "H: Operator reviews the outage and its cause")),
    ("Scenario E — Cloud Deletion Attempt",
     "An unauthorised person attempts to delete preserved recordings or change retention policies.",
     wf("I: Deletion or retention-change request on the vault",
        "S: Retention lock refuses deletion within the retention period; independent administration required for policy changes",
        "S: Audit event recorded in a separately administered log",
        "O: Escalation to the owner authority and second custodian",
        "H: Custodians investigate; credentials revoked if compromised",
        "O: Outcome preserved in the audit history")),
]

TECHNOLOGIES = [
    ("Amazon S3 Object Lock", "WORM retention (governance/compliance modes) and legal holds", "Mode semantics, cost, region, key ownership with SSE-KMS"),
    ("Azure Blob Storage immutability policies", "Time-based retention and legal hold", "Policy locking behaviour, cost, region"),
    ("Google Cloud Storage retention policies / Bucket Lock", "Retention policy and object holds", "Locking semantics, cost, region"),
    ("Customer-managed encryption keys", "Keys controlled by the CCTV owner", "Operational burden, recovery design"),
    ("Hardware Security Modules (HSM)", "Hardware-protected key operations", "Cost, availability, integration"),
    ("Key Management Services (KMS)", "Managed key lifecycle and audit", "Who can decrypt; provider access model"),
    ("Mutual TLS", "Authenticated gateway–vault transport", "Certificate lifecycle on many gateways"),
    ("AES-256-GCM (or another authenticated-encryption design)", "Confidentiality + integrity of chunks", "Nonce management, performance on gateways"),
    ("SHA-256 (or a selected modern hash)", "Chunk/package digests and chains", "Algorithm agility"),
    ("Digital signatures", "Signed manifests and exports", "Key custody, verification tooling"),
    ("Trusted timestamping", "Independent proof of when a package existed", "Provider trust, availability"),
    ("WORM / object-lock storage", "Deletion resistance within retention", "Retention must be configured correctly"),
    ("Independent cloud replication", "Second copy under separate administration", "Doubles storage; cross-region cost"),
    ("Secure camera gateways", "Edge encryption, buffering, no public camera exposure", "Hardware, updates, physical security"),
    ("FFmpeg/FFprobe and PyAV", "Video inspection for continuity and forensics", "Already used by TRACE-AI forensics"),
]
CRITERIA = ["Security", "Reliability", "Cost per camera per month", "Storage cost", "Network bandwidth", "Upload latency",
            "Regional availability", "Data residency", "Key ownership", "Vendor lock-in", "Retention guarantees", "Recovery",
            "Scalability"]

# Storage & bandwidth planning (illustrative; decimal units: 1 GB = 10^9 bytes, 1 TB = 10^12 bytes).
ASSUMPTIONS = {
    "resolution": "1080p", "fps": 15, "video_mbps": 2.0, "audio_kbps": 64, "hours_per_day": 24, "retention_days": 30,
    "replicas": 2, "overhead_pct": 2.0, "headroom_pct": 25.0,
}
ASSUMPTION_NOTES = [
    "Resolution 1080p at 15 fps, H.264 at about 2.0 Mbps video (scene-dependent; motion and night noise raise it)",
    "Audio 64 kbps where audio is recorded",
    "Continuous recording 24 hours per day",
    "Retention 30 days (owner-configurable; legal preservation holds can extend specific packages)",
    "2 stored copies: primary vault + one independent replica (redundancy overhead ×2)",
    "2 % container, manifest and encryption overhead",
    "25 % upload headroom for retries and recovery bursts",
    "Prices are NOT assumed: cost = stored GB-months × your provider's price + retrieval GB × retrieval/egress price",
]


def storage_plan(cameras: int, video_mbps: float = 2.0, audio_kbps: float = 64, hours_per_day: float = 24,
                 retention_days: float = 30, replicas: int = 2, overhead_pct: float = 2.0,
                 headroom_pct: float = 25.0) -> Dict[str, float]:
    """Illustrative planning numbers from explicit assumptions (decimal units)."""
    mbps_per_cam = video_mbps + audio_kbps / 1000.0
    gb_day_per_cam = mbps_per_cam * 1e6 * 3600 * hours_per_day / 8 / 1e9 * (1 + overhead_pct / 100)
    upload_gb_day = gb_day_per_cam * cameras
    stored_tb = upload_gb_day * retention_days * replicas / 1000
    sustained_mbps = mbps_per_cam * cameras * (1 + overhead_pct / 100)
    return {"cameras": cameras, "gb_day_per_camera": gb_day_per_cam, "upload_gb_day": upload_gb_day,
            "upload_tb_month": upload_gb_day * 30 / 1000, "stored_tb": stored_tb, "sustained_mbps": sustained_mbps,
            "provisioned_mbps": sustained_mbps * (1 + headroom_pct / 100)}


PLAN_ROWS = [storage_plan(n) for n in (1, 10, 50, 100)]

SAFEGUARDS = [
    ("Ownership & consent", "Only cameras owned by, and lawfully installed for, the organisation; registered and authorised"),
    ("Access control", "Role-based, least-privilege access; MFA; dual approval for decryption and release"),
    ("Keys", "Owner-controlled keys; multi-custodian recovery; secure succession and ownership transfer"),
    ("Purpose limitation", "Access tied to a stated purpose and incident; no unrestricted browsing of footage"),
    ("Retention & deletion", "Owner-configured retention; deletion at expiry by policy; legal preservation holds"),
    ("Data residency", "Storage region chosen to meet residency requirements"),
    ("Auditability", "Every access, approval, export, retention change and deletion attempt recorded independently"),
    ("Incident response & testing", "Security testing, privacy review and a response plan before any pilot"),
    ("Law", "Applicable Indian data-protection and surveillance requirements — e.g. the Digital Personal Data Protection "
            "Act, 2023 and its Rules, the Information Technology Act, 2000 and electronic-evidence rules — subject to legal review"),
    ("Investigative access", "Ordinary owner access is distinct from legally authorised investigative access"),
    ("Prohibitions", "No unauthorised interception of private CCTV networks; no automatic external law-enforcement "
                     "dispatch; no automatic accusation of a person based on recording gaps"),
]

INTEGRATIONS = [
    ("TRACE-AI SENTINEL → ANTI-CRIME", "Flagship anti-deletion and evidence-persistence capability", "Future proposal"),
    ("PROTECT", "Live CCTV ingestion events and recording-continuity alerts (camera disconnected, upload gap)",
     "Proposed; PROTECT today monitors RTSP/recorded streams with local-only alerts"),
    ("INVESTIGATE", "Authorised evidence retrieval into a case through intake, Gatekeeper and custody",
     "Proposed; intake and custody exist today"),
    ("Digital Forensics 2.0", "Verification and original-vs-submitted comparison using the existing six workstations",
     "Proposed; the six workstations exist and are not duplicated"),
    ("Evidence Graph", "Relationships between cameras, recordings, preserved packages, incidents and forensic findings",
     "Proposed; the evidence graph exists today"),
    ("Evidence & custody foundation", "Provenance, access history and audit of every release", "Proposed; custody exists today"),
]

FOUR_CLAIMS = [
    ("Future Vision content", "Implemented — this page describes CSEV"),
    ("Actual CSEV software", "Not implemented"),
    ("Cloud architecture research", "Proposed research; no vendor selected; no cloud deployed"),
    ("Real-world CCTV validation", "Not performed"),
]
