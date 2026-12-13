"""Shared foundations, research, technology tables, roadmap and the hierarchy for the Future Vision section."""
from ui.future_vision.model import wf

GUIDING_STATEMENTS = [
    "A community where people are not left without help simply because nobody knew they needed it.",
    "The purpose of intelligence should not only be to identify danger, but also to make it easier for someone to save a life.",
    "Intelligence that helps people help people.",
]
CENTRAL_MESSAGE = ("TRACE-AI begins with intelligent investigation. TRACE-AI SENTINEL expands that intelligence toward "
                   "preventing crime, protecting people, coordinating assistance and making communities safer.")
TAGLINE = "From intelligent investigation to proactive protection and community assistance."
INTRO = ("TRACE-AI today is an investigation platform built on three divisions — FIND, INVESTIGATE and PROTECT — with "
         "digital forensics at its heart. TRACE-AI SENTINEL is the proposed expansion into a broader intelligent "
         "ecosystem with exactly two missions, ANTI-CRIME and SAFETY. A shared ADVANCED INTELLIGENCE programme supplies "
         "the technology for both missions and for the existing platform; it is not a third mission. Everything in this "
         "section is roadmap content: inclusion is not a claim of implementation, and illustrative text is never live "
         "system output.")

FOUNDATION_DIVISIONS = [
    ("FIND", "Recorded-footage object search (HOME mode active; SHOP inactive)."),
    ("INVESTIGATE", "Evidence intake, digital forensics, audio, graph, timeline, 3D reconstruction and reports."),
    ("PROTECT", "Live RTSP and recorded monitoring, rules, alert centre; local-only notifications."),
]
SHARED_INTELLIGENCE = [
    "Computer vision", "Visual-language intelligence", "Detection and tracking", "Anonymous cross-camera association",
    "Audio intelligence", "Digital forensics", "Multimodal intelligence", "Evidence Graph and network analysis",
    "Geospatial intelligence", "Spatial infrastructure graphs", "Sensor fusion", "Event and risk intelligence",
    "Hybrid 3D reconstruction", "Investigator AI assistant", "AI benchmarking and model governance",
    "Security, privacy and reliability",
]

# 7.1-7.9 shared foundations (each with a compact workflow).
FOUNDATIONS = [
    {"id": "F1", "name": "Event Intelligence Engine",
     "purpose": "A common event schema used by every module: source, time, location, severity, confidence, evidence, "
                "verification status and expiry.",
     "responsibilities": ["event_id, source_id, camera/sensor, time window, geometry/zone, event type",
                          "Confidence and uncertainty; evidence references; model version",
                          "Observed / estimated / predicted / human-verified kept distinct", "Expiry and audit"],
     "workflow": wf("I: Camera, sensor, audio or human report", "S: Normalize into the common event schema",
                    "S: Attach evidence references, confidence and expiry", "H: Reviewer verifies or rejects",
                    "O: Verified record, expiry and audit")},
    {"id": "F2", "name": "Risk and Severity Engine",
     "purpose": "Configurable severity and escalation policies; persistence, corroboration, deduplication and suppression.",
     "responsibilities": ["Explicit, configurable policy per domain", "Persistence windows and corroboration rules",
                          "A model score is never a confirmed emergency", "Human workflow for consequential events"],
     "workflow": wf("I: Normalized event", "S: Apply domain policy: persistence, corroboration, context",
                    "S: Assign a severity tier with stated uncertainty", "H: Human confirms consequential escalations",
                    "O: Escalate, suppress or expire under policy")},
    {"id": "F3", "name": "Alert Operations Centre",
     "purpose": "Central alert intake, deduplication, prioritization, acknowledgement, status and controlled escalation.",
     "responsibilities": ["Queue, acknowledge, assign, escalate, resolve", "Notes, evidence and audit",
                          "Role-based access", "Local-only boundary until external channels are authorized"],
     "workflow": wf("I: Alerts from all modules", "S: Deduplicate and group into incidents; prioritize",
                    "H: Operator acknowledges and assigns", "H: Controlled escalation under approved policy",
                    "O: Resolution, expiry and audit")},
    {"id": "F4", "name": "Geospatial & Floor-Plan Engine",
     "purpose": "Map-based locations, camera coverage, responder routes, hazard zones and access points.",
     "responsibilities": ["Camera coordinates and FOV", "Roads, routes, floors, rooms, exits and resources",
                          "Represent uncertainty, occlusion and stale cameras",
                          "Three logically distinct graph layers (see table below)"],
     "workflow": wf("I: Base map, floor plans and site survey", "S: Register cameras, zones, exits and resources",
                    "S: Compute coverage and routes with stated assumptions", "H: Site owner validates the map",
                    "O: Versioned map used by alerts and responders")},
    {"id": "F5", "name": "Sensor Registry & Fusion",
     "purpose": "Camera and physical-sensor registration, calibration, health and event correlation.",
     "responsibilities": ["Sensors: door/contact, occupancy, floor pressure, temperature, smoke, gas, water, vibration, "
                          "RFID and machine telemetry", "Type, location, calibration, health, battery, connectivity, thresholds, owner",
                          "Sensor failure is a health event; a missing signal is not proof of safety"],
     "workflow": wf("I: Register sensor and camera with location and owner", "S: Calibrate and monitor health",
                    "S: Correlate sensor readings with camera evidence", "H: Maintainer resolves faults and validates thresholds",
                    "O: Corroborated events and health history")},
    {"id": "F6", "name": "Voice Alert Engine",
     "purpose": "Contextual voice alerts with severity, acknowledgement, deduplication and escalation.",
     "responsibilities": ["Zone announcements, siren and language", "Repeat policy and quiet hours",
                          "Avoid alarm fatigue; test audibility and comprehension", "Never announce private information"],
     "workflow": wf("I: Verified or precautionary event", "S: Select zone, language and severity template",
                    "O: Announce and await acknowledgement", "H: Person on site acknowledges or escalates",
                    "O: Deduplicate, repeat or stop; audit")},
    {"id": "F7", "name": "Mobile & Responder Layer",
     "purpose": "User requests, trusted contacts, volunteer acknowledgement, directions, responder status and closure.",
     "responsibilities": ["Authorized alerts and acknowledgement", "Directions and status", "User-controlled sharing",
                          "Recipient minimization; professional responders take priority"],
     "workflow": wf("I: Request or alert", "S: Route to eligible, opted-in recipients only",
                    "H: Responder accepts", "S: Directions and live status", "O: Closure, expiry and audit")},
    {"id": "F8", "name": "Evidence & Audit Foundation",
     "purpose": "Source references, provenance, custody, access control, audit and report generation.",
     "responsibilities": ["Originals, derivatives and hashes", "Processing and model versions", "User actions and exports",
                          "Tamper-evident audit, least privilege, retention and secure deletion"],
     "workflow": wf("I: Original evidence", "S: Hash, register custody and provenance",
                    "S: Link every derivative and finding to its source", "H: Reviewer decisions recorded",
                    "O: Reproducible, auditable report")},
    {"id": "F9", "name": "Model Registry & Governance",
     "purpose": "Datasets, models, evaluation, versions, calibration, drift and deployment approval.",
     "responsibilities": ["Dataset provenance and model versions", "Thresholds and calibration", "Validation, deployment and rollback",
                          "No unvalidated auto-learning in production; guard against poisoning, drift and bias"],
     "workflow": wf("I: Candidate model or dataset", "S: Benchmark on held-out representative data",
                    "H: Approve or reject with evidence", "S: Version, deploy and monitor drift",
                    "O: Roll back when performance degrades")},
]

GRAPH_LAYERS = [
    ("Spatial Infrastructure Graph", "Cameras, roads, junctions, gates, buildings, zones, exits, landmarks, resources",
     "Road/path connectivity, camera coverage, access connections",
     "Where are cameras and places? Which paths connect them? Which cameras could see this location?"),
    ("Dynamic Event Graph", "Events, alerts, observations, time windows, zones, response actions, verification records",
     "Occurred-at, detected-by, near-in-time, potentially-related, corroborates, escalated-to, resolved-by",
     "What happened or may be happening? What supports it? Who was alerted and what happened next?"),
    ("Cross-Camera Track Graph", "Anonymous tracklets and candidate sightings in individual cameras",
     "Candidate-same-track, possible-handoff, temporally-compatible, spatially-plausible",
     "Could separate sightings be the same moving subject/object? How strong is the match?"),
]

INTEGRATED_TIMELINE = {
    "name": "Integrated Incident Timeline — how NIN, audio, video and the Evidence Graph work together",
    "purpose": "One SENTINEL/TRACE-AI event links location, camera, video observation, anonymous tracklet, acoustic event, "
               "speech segment, transcript, speaker cluster, forensic integrity result, responder notification, human review "
               "and the final case record — each link keeping provenance and uncertainty.",
    "workflow": wf("I: A camera in a mapped zone detects a possible incident (timestamped video observation)",
                   "I: An associated microphone records a sharp impact and shouting-like acoustic event",
                   "S: Audio Intelligence extracts the candidate event, speech segments and anonymous speaker turns",
                   "S: The spatial graph identifies nearby coverage and relevant downstream zones",
                   "S: Cross-camera tracking proposes candidate observations with confidence; no identity is asserted",
                   "S: The Dynamic Event Graph links observation, audio evidence, candidate handoffs and notifications",
                   "H: An authorized reviewer inspects video, waveform, transcript and graph relationships",
                   "H: If an emergency, the approved local response protocol is followed (external integration only if authorized)",
                   "O: Evidence preserved with hashes, lineage, audit records and a reproducible report"),
}

SAFEGUARDS = [
    ("Identity / profiling", "No automatic identity inference by default; anonymous track IDs are not identity. Never infer "
                             "criminality from masks, clothing, appearance, presence or ordinary movement."),
    ("Children / dependents", "No cameras in bedrooms or bathrooms; minimize retention; restrict access; never replace "
                              "supervision or physical inspection."),
    ("Medical / welfare", "A fall or posture is a prompt to check, not a diagnosis. Crowd or welfare cues are not proof of a "
                          "medical emergency."),
    ("Wildlife", "Separate detection, species, venomousness and behaviour. Never instruct untrained people to capture, "
                 "handle, poison or kill."),
    ("FOODBRIDGE", "CCTV gives approximate visual/geographical context only. A volunteer submits the request. No automated "
                   "hunger/homelessness labels, facial recognition, identity profiles or cross-camera tracking."),
    ("Women's safety / location", "SOS and location sharing are user-controlled and limited to selected recipients."),
    ("Workplace monitoring", "Transparent, purpose-limited policies; no automatic discipline from unvalidated outputs."),
    ("Evidence / forensics", "Preserve originals; record provenance; explain pre-upload manipulation limits; do not "
                             "overstate authenticity."),
    ("External dispatch", "Police, ambulance, fire, SMS, email or webhook delivery needs explicit authorization, an approved "
                          "integration and protocols. Current PROTECT notifications are local-only."),
    ("Infrastructure control", "No automatic pumps, valves, power, doors or machinery without approved engineered fail-safe "
                               "integration and authorization."),
    ("Data sharing", "Prefer event metadata to unrestricted raw video; consent, role access, retention, encryption, audit "
                     "and correction paths."),
    ("Uncertainty", "Observed, estimated, predicted, candidate, human-verified and inconclusive stay separate. Missing data is "
                    "not evidence of safety."),
]

# Visual intelligence versus conventional sensor intelligence (research comparison).
SENSOR_DIMENSIONS = [
    ("Detection accuracy", "Strong for visible objects, actions and interactions in good views; varies with model and scene.",
     "Strong for the single physical quantity measured (smoke, gas, moisture, vibration, contact).",
     "Can corroborate a measurement with visual context; accuracy depends on both parts."),
    ("Concealed hazards", "Cannot see inside walls, pipes, cabins out of view or invisible gases.",
     "Designed for concealed or invisible conditions (gas, hidden leaks, occupancy).",
     "Sensor detects the concealed hazard; the camera shows the surrounding scene."),
    ("Environmental conditions", "Degrades with darkness, glare, rain, fog, smoke and occlusion.",
     "Usually unaffected by lighting; affected by placement, drift and interference.",
     "One modality can cover the other's weak conditions, if both are maintained."),
    ("Coverage & blind spots", "Wide area per camera but blind spots, occlusion and out-of-frame events.",
     "Point coverage: only where the sensor is installed.",
     "Map both coverages; gaps remain where neither reaches."),
    ("False alarms", "Look-alikes, reflections, shadows and ambiguous actions.",
     "Triggers without context (steam on a smoke sensor, a pet on a motion sensor).",
     "Cross-checking can reduce false alarms but adds correlation errors."),
    ("Detection latency", "Frame sampling plus inference time.", "Often near-instant for the measured threshold.",
     "Fast sensor trigger plus visual confirmation may add review time."),
    ("Reliability", "Depends on stream health, model drift and camera maintenance.",
     "Depends on battery, connectivity and calibration.", "More components to monitor; failure modes must be visible."),
    ("Privacy", "Captures people and scenes; needs strict governance.", "Usually lower personal-data exposure.",
     "Use the least intrusive mix that meets the safety goal."),
    ("Cost", "Reuses existing cameras; compute cost for inference.", "Low per unit, but many units for wide areas.",
     "Highest installation cost; justified only where measured benefit exists."),
    ("Maintenance", "Lens cleaning, firmware, re-calibration, model updates.", "Battery, calibration and replacement cycles.",
     "Both maintenance programmes, plus fusion logic."),
]
SENSOR_CONCLUSION = ("The choice is use-case dependent. Visual AI is not presumed superior: gas needs gas sensors, hidden "
                     "leaks need moisture or flow sensors, while pet–visitor interactions or blocked exits are visual "
                     "questions. Hybrid sensing is preferable where visual evidence and physical measurements complement "
                     "each other — and is chosen per use case only on measured evidence.")
SENSOR_RESEARCH_WORKFLOW = wf(
    "I: Define one use case and its ground truth",
    "S: Build sensor-only and vision-only baselines",
    "I: Collect consented, representative data with identical labels and time windows",
    "S: Measure detection, misses, false alarms, context and response usefulness",
    "S: Test occlusion, blind spots, lighting, connectivity and sensor faults",
    "S: Compare latency, cost, installation, maintenance, privacy and reliability",
    "H: Choose visual, sensor or combined per use case from measured evidence",
    "O: Document why the chosen approach is justified",
)

CAPABILITY_LADDER = [
    ("Object detection", "What visible objects are present?", "Person, motorcycle, dog, bag, vehicle, snake-like animal"),
    ("Object tracking", "Where does an object move across frames?", "Anonymous tracklet and path"),
    ("Action recognition", "What observable action occurs?", "Approach, opening, carrying, falling, climbing"),
    ("Interaction understanding", "Which entities interact?", "Person–vehicle; dog–visitor; worker–forklift"),
    ("Temporal reasoning", "What sequence occurred?", "Approach → touch → attempt → movement"),
    ("Scene understanding", "What is happening overall?", "Crowd congestion, water pooling, blocked exit"),
    ("Spatial reasoning", "Where; which cameras/resources matter?", "Coverage, route graph, room/floor"),
    ("Context-aware alerting", "Who needs to know, when and why?", "Zone alert with evidence, uncertainty and expiry"),
]

MODEL_CANDIDATES = [
    ("Closed-set detection", "YOLO11s at 1280 px (existing; YOLOv8n fallback)", "RF-DETR Nano, RT-DETR small, specialist detectors", "Research candidate"),
    ("Vision-language retrieval", "Colour-histogram reference search (existing)", "CLIP, SigLIP, FAISS/ANN index", "Research candidate"),
    ("Open-vocabulary detection", "—", "Grounding / open-vocabulary detectors", "Research candidate"),
    ("Tracking", "ByteTrack (existing default)", "BoT-SORT, OC-SORT and others", "Research candidate"),
    ("Anonymous Re-ID", "OSNet (existing)", "Other anonymous Re-ID embeddings", "Research candidate"),
    ("Speech recognition", "Faster-Whisper (existing)", "Multilingual alternatives", "Research candidate"),
    ("Diarization / speaker embeddings", "Baseline MFCC clustering (existing, unvalidated)", "Diarization models", "Research candidate"),
    ("Audio events", "PANNs CNN14 (existing)", "Sound-event and acoustic-scene models", "Research candidate"),
    ("Action / temporal events", "—", "Action-recognition and temporal models", "Research candidate"),
    ("Segmentation & features", "—", "SAM 2, DINOv2-style features", "Research candidate"),
    ("Forensics", "11 video tests, EXIF/ELA, audio integrity (existing)", "Validated manipulation detectors, C2PA, PRNU", "Research candidate"),
]
DATASETS = [
    ("Object detection", "COCO, VisDrone, task-specific annotated CCTV/evidence footage"),
    ("Tracking / Re-ID", "MOT17, MOT20, representative multi-camera CCTV clips"),
    ("Anomaly / activity", "UCF-Crime and curated event-specific datasets"),
    ("Speech recognition", "LibriSpeech plus multilingual and noisy speech datasets"),
    ("Audio events", "Sound-event datasets and task-specific acoustic recordings"),
    ("Diarization", "Speaker-diarization datasets with overlap and noise"),
    ("Forensics", "Manipulation, compression, splice, frame-drop and re-encoding datasets"),
    ("Wildlife", "Expert-labelled, deduplicated reptile/insect data with hard negatives"),
    ("Operational validation", "Consented, representative TRACE-AI footage held out from training"),
]
METRICS = [
    ("Detection", "mAP50, mAP50-95, precision, recall, false positives/negatives"),
    ("Tracking", "HOTA, IDF1, ID switches, fragmentation, association precision"),
    ("Retrieval", "Precision@K, Recall@K, MRR, query latency"),
    ("Speech", "WER, CER, language-wise error"),
    ("Diarization", "DER, speaker confusion, missed/false turns"),
    ("Forensics", "FPR, FNR, sensitivity, specificity, calibration, inconclusive rate"),
    ("Graph", "Relationship accuracy, dangling references, traversal latency, memory"),
    ("3D", "Spatial/temporal alignment error, traceability, calibration quality"),
    ("Live systems", "FPS, end-to-end latency, availability, dropped frames, recovery time"),
    ("Operations", "Acknowledgement time, duplicate and false alarm rate, workflow completion"),
]
BENCHMARK_RULES = [
    "Same clips, labels, hardware and operating conditions for every compared model",
    "Development/tuning data kept separate from held-out evaluation data",
    "Per-class and per-condition results, not one aggregate score",
    "Measure small/distant objects, low light, occlusion, compression, crowd density and camera changes",
    "Compare accuracy, robustness, latency, memory, privacy, licensing, cost and cloud dependence",
    "Premium is not automatically better; do not replace a working model without measured improvement",
]
HARDWARE_STRATEGY = [
    "Development hardware: AMD Ryzen 7, 16 GB RAM, NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM",
    "Suitable for prototyping and optimized inference, not large-scale foundation-model training",
    "Quantization, frame sampling, batching, sequential specialist inference and CPU/GPU partitioning",
    "Hybrid local/cloud only where privacy, latency, cost and reliability justify it; sensitive evidence stays local",
    "Measure end-to-end latency and throughput, not only model inference time",
]

ROADMAP_STAGES = [
    ("Stage 1 — Strengthen the investigative foundation",
     ["Existing FIND, INVESTIGATE and PROTECT improvements", "Digital forensics", "Audio and visual intelligence",
      "Evidence Graph", "Model benchmarking", "Hybrid 3D validation"],
     "Regression tests; no data loss; source/graph integrity; baseline benchmarks."),
    ("Stage 2 — Advanced intelligence",
     ["Better visual-language search", "Anonymous cross-camera association", "Geospatial camera intelligence",
      "Investigator AI assistant", "Advanced source-integrity methods", "Shared event and risk engine"],
     "Held-out benchmarks; calibrated thresholds; reliable streams and audit."),
    ("Stage 3 — SENTINEL Anti-Crime",
     ["Neighbourhood Intelligence Network (NIN)", "Personal asset protection", "Enterprise protection",
      "Shared security intelligence", "Crime-pattern correlation",
      "CSEV — CCTV Sovereign Evidence Vault (flagship research and development)"],
     "Authorization, consent, site validation, false-positive/negative measurement and human oversight."),
    ("Stage 4 — SENTINEL Safety",
     ["Home and child safety", "Elderly and pet safety", "Hazard detection", "Crowd and emergency intelligence",
      "Women's SOS", "Mobile Community Assist", "Neighbour-to-Neighbour Help Network", "FOODBRIDGE",
      "School, road and workplace safety", "Wildlife and biological hazards", "Water and flood intelligence"],
     "Privacy review, field validation, responder training and rollback."),
    ("Stage 5 — Connected ecosystem",
     ["Authorized participating camera networks", "Sensor fusion", "Geospatial coordination", "Community responders",
      "Approved institutional integrations", "Validated intelligence sharing"],
     "Governance agreements, approved integrations and validated sharing."),
]
PRIORITIES = [
    ("Core / very high", "Digital forensics and evidence lifecycle"), ("Core / very high", "FIND retrieval and detection quality"),
    ("Core / very high", "Evidence Graph correctness and multi-hop analysis"), ("Core / very high", "Audio intelligence and diarization"),
    ("Core / very high", "PROTECT/AOC integration and live reliability"), ("High", "Spatial/geospatial camera coverage"),
    ("High", "Hybrid 3D reconstruction"), ("High", "NIN neighbourhood pilot"), ("High", "Child/home and elderly safety"),
    ("High", "Crowd fall and ambulance coordination"), ("High", "Personal/warehouse asset protection"),
    ("High", "School bus safety"), ("Medium-high", "Industrial, road, pet and playground safety"),
    ("Usability enhancement", "Mobile-first FIND/PROTECT (remote mobile CCTV viewing already exists)"),
]

COMMUNITY_ASSIST_COMPARISON = [
    ("Mobile Community Assist", "Location-based coordination of opted-in helpers and responders for community incidents.",
     "Authorized request → eligible helpers → acceptance → directions/status → close or professional escalation"),
    ("Neighbour-to-Neighbour Help Network", "A dedicated, verified, opted-in network of residents helping each other.",
     "Resident request → membership/consent check → nearby neighbours → acceptance → status → complete/expire/escalate"),
    ("FOODBRIDGE", "Humanitarian food assistance raised by a human volunteer and fulfilled by registered donors.",
     "Volunteer observes → manual request → consent → approximate marker → donors notified → fulfilment/decline/expiry"),
]
