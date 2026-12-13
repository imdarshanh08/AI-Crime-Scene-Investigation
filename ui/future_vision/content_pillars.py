"""Five Strategic Pillars, AI-Embedded Intelligent CCTV Flagship, Proposed CCTV Capabilities (E1-E7) & AGRI-FIND (E8).

PROPOSED FUTURE DEVELOPMENT ONLY. Nothing in this module is implemented operationally in TRACE-AI today;
inclusion is roadmap specification only, never courtroom admissibility guarantees, universal accuracy, or autonomous response.
(UI wording avoids terms reserved by tests/test_m14b_review_scope_and_claims.py for implemented guarantees.)
"""
from __future__ import annotations

from typing import Dict, List

from ui.future_vision.model import innovation, wf

VISION_EVOLUTION: List[str] = [
    "SOFTWARE-BASED CCTV INTELLIGENCE",
    "AI EMBEDDED INSIDE CCTV CAMERAS",
    "DISTRIBUTED CAMERA INTELLIGENCE",
    "SOVEREIGN EVIDENCE PRESERVATION",
    "ADVANCED INTELLIGENCE & HUMAN IMPACT",
]

PILLAR_META: List[Dict] = [
    {
        "num": "PILLAR 01",
        "title": "Intelligent Hardware",
        "tab": "Pillar 01 · Intelligent Hardware",
        "summary": "Shift from post-hoc software analysis toward AI-Embedded Intelligent CCTV cameras with self-aware hardware diagnostics and dynamic blind-spot mapping.",
        "items": ["Flagship: AI-Embedded Intelligent CCTV", "E1 · Self-Aware CCTV", "E2 · Intelligent Blind-Spot Awareness"],
    },
    {
        "num": "PILLAR 02",
        "title": "Distributed Intelligence",
        "tab": "Pillar 02 · Distributed Intelligence",
        "summary": "Authorised camera-to-camera event handoffs, anonymous cross-camera correlation, and coordinated recovery when a camera is obstructed or displaced.",
        "items": ["E3 · Camera-to-Camera Intelligence Handoff", "E4 · Intelligent Camera Recovery", "A1 · NIN · C2 · A4 · A5"],
    },
    {
        "num": "PILLAR 03",
        "title": "Evidence Sovereignty",
        "tab": "Pillar 03 · Evidence Sovereignty",
        "summary": "Autonomous event-triggered preservation, cryptographic hash chains, and sovereign retention-locked replication via the existing CSEV flagship.",
        "items": ["Flagship: CSEV (preserved)", "E5 · Autonomous Evidence Preservation Trigger", "C5 · C6 · C15 Forensics"],
    },
    {
        "num": "PILLAR 04",
        "title": "Resilient & Responsible Surveillance",
        "tab": "Pillar 04 · Resilient & Responsible",
        "summary": "Survivability through connectivity outages with local ring-buffering alongside on-device privacy masking, auditable access, and strict retention governance.",
        "items": ["E6 · Resilient Offline Intelligence", "E7 · Privacy-First Intelligent CCTV", "C4 · C14 Platform Resilience"],
    },
    {
        "num": "PILLAR 05",
        "title": "Advanced Intelligence & Human Impact",
        "tab": "Pillar 05 · Impact, AGRI-FIND & SENTINEL",
        "summary": "AGRI-FIND proposal alongside TRACE-AI SENTINEL's two missions (ANTI-CRIME & SAFETY), FOODBRIDGE, community assistance, and shared investigative intelligence.",
        "items": ["E8 · AGRI-FIND", "SENTINEL ANTI-CRIME (A1–A5)", "SENTINEL SAFETY (B1–B18, FOODBRIDGE)", "ADVANCED (C1–C15)"],
    },
]

# ---------------------------------------------------------------- Flagship #1: AI-EMBEDDED INTELLIGENT CCTV
EMBEDDED_NAME = "AI-EMBEDDED INTELLIGENT CCTV"
EMBEDDED_VISION = "Today, we bring intelligence to CCTV footage. Tomorrow, we want to bring intelligence directly into the CCTV camera itself."
EMBEDDED_HIERARCHY = "PILLAR 01 · INTELLIGENT HARDWARE → Flagship Concept → AI-Embedded Intelligent CCTV"
EMBEDDED_EVOLUTION = (
    "TRACE-AI currently processes recorded evidence and local RTSP feeds on host workstations (FIND, INVESTIGATE, "
    "PROTECT). The next architectural horizon embeds inference directly inside purpose-built camera hardware so "
    "detections, zone alerts, and cryptographic event triggers happen at the sensor edge — while heavier forensic "
    "reconstruction, cross-camera synthesis, and large-scale queries continue running on authorised edge servers or "
    "central TRACE-AI workstations."
)
EMBEDDED_HARDWARE_LAYERS: List[tuple[str, str]] = [
    ("Image sensor", "High-dynamic-range low-light CMOS optical sensor producing raw calibrated frames inside sealed hardware."),
    ("Embedded CPU", "System-on-chip host controller managing camera OS, RTSP/stream packaging, health telemetry, and policy gates."),
    ("NPU / AI accelerator", "Dedicated neural processing unit executing INT8/FP16 vision detectors without streaming raw video over WAN."),
    ("On-device AI/ML inference", "Low-latency local object detection, anonymous tracklet extraction, and temporal event scoring."),
    ("RAM and local storage", "System DRAM plus wear-levelled flash / microSD / NVMe ring buffer for resilient outage recording."),
    ("Network connectivity", "PoE Gigabit Ethernet or cellular uplink carrying authenticated metadata alerts and approved evidence transfers."),
    ("Edge-processing capabilities", "Coordinate local inference cleanly while escalating heavy cross-camera correlation or 3D jobs to edge servers."),
]
EMBEDDED_CAPABILITIES: List[str] = [
    "On-device object detection",
    "Local object tracking",
    "Real-time event analysis",
    "Restricted-zone monitoring",
    "Preliminary safety-event detection",
    "Event-triggered evidence preservation",
    "Communication with authorised edge infrastructure",
]
EMBEDDED_EDGE_BOUNDARY = (
    "Scope boundary: lightweight per-camera detection, health diagnostics, and zone rules belong on-device; "
    "heavyweight cross-camera Re-ID, multi-modal audio/video correlation, Blender 3D reconstruction, and multi-hour "
    "forensic examination still require authorised edge servers or central infrastructure."
)
EMBEDDED_FLAGSHIP: Dict = innovation(
    id="IEC",
    name=EMBEDDED_NAME,
    part="pillars",
    group="Pillar 01 · Intelligent Hardware",
    hierarchy=EMBEDDED_HIERARCHY,
    status="Future proposal",
    also=["Research candidate"],
    purpose=EMBEDDED_EVOLUTION,
    environments=[
        "Authorised perimeter gates and campuses",
        "Remote infrastructure and substations",
        "Smart neighbourhoods (NIN nodes)",
        "Agricultural compounds and warehouses",
    ],
    intelligence=EMBEDDED_CAPABILITIES,
    workflow=wf(
        "I: CMOS optical sensor captures timestamped frames inside authenticated camera enclosure",
        "S: On-device NPU executes quantised object detection and local anonymous tracking",
        "S: Embedded CPU evaluates restricted zones, preliminary safety heuristics, and stream health",
        "S: Event trigger packages source segment and SHA-256 hash in local ring buffer",
        "O: Authorised edge/central infrastructure receives event alert and optional preservation request",
        "H: Human operator reviews alert, evidence clip, and camera health before any consequential action",
    ),
    technologies=[
        "Edge NPU SoC (INT8/FP16 quantised YOLO11 / RT-DETR candidates)",
        "ONNX Runtime / TensorRT / OpenVINO embedded inference runtimes",
        "Hardware root-of-trust key element + SHA-256 segmenter",
        "TRACE-AI PROTECT + CSEV gateway integration (proposed)",
    ],
    benefit="Cuts bandwidth overhead, detects incidents at the lens edge, and triggers preservation earlier during outages.",
    safeguards=[
        "PROPOSED FUTURE DEVELOPMENT — zero embedded NPU firmware is shipped or validated in TRACE-AI today",
        "Detections and preliminary safety cues stay labelled ESTIMATED / unverified until human review",
        "No autonomous emergency dispatch, biometric face ID, or remote tampering actuation",
        "Heavy multi-camera or forensic workloads escalate explicitly to authorised edge/central servers",
    ],
    metrics=[
        "On-device FPS, watts per inference, and thermal throttling threshold",
        "Small/low-light INT8 quantisation recall drop vs FP16 workstation baseline",
        "Alert-to-edge delivery latency and outage ring-buffer integrity rate",
    ],
    keywords="embedded cctv edge npu ai camera hardware cutaway sensor cpu inference",
)

# ---------------------------------------------------------------- Proposed Intelligent CCTV Capabilities (E1-E7) + AGRI-FIND (E8)
VISUAL_BY_ID: Dict[str, tuple[str, str]] = {
    "IEC": ("ai_embedded_cctv_cutaway.jpg", "Illustrative hardware cutaway: optical lens, CMOS sensor, embedded ARM processor, dedicated AI NPU silicon, local ring-buffer storage, and PoE uplink (Proposed Future Development)."),
    "E1": ("self_aware_cctv_health.jpg", "Self-Aware CCTV concept: continuous monitoring of lens obstruction, blur, optical tilt displacement, internal heat, and link stability."),
    "E2": ("blindspot_awareness.jpg", "Intelligent Blind-Spot Awareness: volumetric camera FOV coverage, pillar/object occlusion shadow zones, and coordinated neighbouring-camera assistance."),
    "E3": ("camera_to_camera_handoff.jpg", "Camera-to-Camera Intelligence Handoff: synchronised event notifications and anonymous corridor observations shared across neighbouring camera zones."),
    "E5": ("autonomous_evidence_preservation.jpg", "Autonomous Evidence Preservation Trigger: edge segment extraction, SHA-256 hash chaining, and confirmed transfer into the CSEV vault."),
    "E6": ("resilient_offline_cctv.jpg", "Resilient Offline Intelligence: local NPU inference and encryption-protected NVMe ring buffering during WAN outages, followed by verified queue synchronisation."),
    "E7": ("privacy_first_cctv.jpg", "Privacy-First Intelligent CCTV: on-camera polygon privacy masking, metadata-only forwarding, and role-governed auditable raw retrieval."),
    "E8": ("agrifind.jpg", "AGRI-FIND proposed concept: edge visual monitoring across farm sheds, equipment gates, crop rows, and water channels (unrecovered external specification gap disclosed below)."),
}

CAMERA_RECOVERY_SCENARIO = wf(
    "I: Compromised camera detects sudden optical blackout, severe blur/covering, or IMU/view-angle shift",
    "S: Self-Aware health engine classifies node as COMPROMISED / COVERAGE_DEGRADED and records exact disruption timestamp",
    "S: Coverage engine maps lost FOV polygon against the Spatial Infrastructure Graph to identify blind-spot impact",
    "O: Authorised monitoring infrastructure (PROTECT / AOC) receives a tampering/health fault alert (not confirmed crime)",
    "S: Neighbouring cameras covering adjacent approaches preserve high-priority footage and log cross-camera observation windows",
    "H: Operator reviews the coverage-disruption timeline, neighbour clips, and dispatches physical inspection if needed",
)

AGRI_RECOVERY_NOTE = (
    "Source-Recovery Disclosure (Mandatory Accuracy Check): Search of c:\\CrimeInvestigationAI (documentation, source modules, "
    "ledger, `.claude/`, `.agents/`, and conversation logs) recovered only references to existing `FIND` visual retrieval, "
    "`B17 Wildlife & Biological Hazard Intelligence` ('Agricultural environments'), `B18 Water Leakage & Flood Intelligence`, "
    "and `B13 FOODBRIDGE`. Prior external notes/PDFs (`MASTER.pdf`, `TRACE_AI_MASTER_FUTURE_SCOPE_COMPLETE_v4.pdf`, "
    "`TRACE_AI_SENTINEL_ORGANIZED_MASTER_FUTURE_VISION.pdf`) cited in the 2026-12-02 ledger are not stored in the workspace, "
    "and no standalone historical `AGRI-FIND` specification file was found. Therefore, specific unrecovered field goals are "
    "marked Pending Owner Brief Recovery rather than invented or replaced with a generic crop-yield app."
)

PILLAR_ITEMS: List[Dict] = [
    innovation(
        id="E1",
        name="Self-Aware CCTV — Camera Health Intelligence",
        part="pillars",
        group="Pillar 01 · Intelligent Hardware",
        hierarchy="PILLAR 01 · INTELLIGENT HARDWARE → E1 · Self-Aware CCTV",
        status="Future proposal",
        purpose=(
            "Ensure every camera continuously audits and reports its own surveillance capability so operators learn "
            "immediately when lens fouling, focus blur, physical displacement, thermal stress, or network/storage faults "
            "compromise situational awareness."
        ),
        environments=["Outdoor perimeter cameras", "Dusty industrial / agricultural yards", "Public transit & residential gates"],
        intelligence=[
            "Lens obstruction detection (spray paint, cloth cover, spider webs, foliage)",
            "Blur and image-quality degradation monitoring (defocus, smear, IR glare)",
            "Camera displacement and viewing-angle change detection (homography / IMU shift)",
            "Overheating and hardware-health monitoring (SoC thermal sensors, power brownouts)",
            "Storage and network instability detection (bad sectors, packet jitter, dropped GOPs)",
            "Camera health history and alerts logged chronologically",
        ],
        workflow=wf(
            "I: Continuous optical statistics, frame quality metrics, and embedded SoC telemetry",
            "S: Compare current lens edge sharpness, reference keypoint layout, and temperature against calibrated baseline",
            "S: Classify fault type (OBSTRUCTED, BLURRED, DISPLACED, OVERHEATING, STORAGE_FAULT)",
            "O: Surface camera health alert distinctly from security alerts (building on PROTECT BoundedCameraMonitor)",
            "H: Maintainer or security lead inspects health history and schedules physical service",
        ),
        technologies=["Reference-frame feature homography", "Laplacian / MTF blur & edge-density metrics", "SoC thermal & SMART telemetry"],
        benefit="Stops silent blind cameras: broken surveillance becomes immediately visible in health logs rather than discovered weeks later.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — extends current PROTECT blackout/freeze checks only on design roadmap",
            "A health fault is reported strictly as a reliability event, never automatically accused as intentional sabotage",
        ],
        metrics=["Obstruction & angle-shift detection sensitivity", "Weather/insect false-fault rate", "Mean time to fault alert"],
        foundation_note="Builds directly on existing `services/protect/live_monitor.py` blackout (`TAMPER_SUSPECTED`), freeze (`DEGRADED`), and queue-drop telemetry.",
        keywords="self aware health lens obstruction blur displacement overheating camera diagnostics",
    ),
    innovation(
        id="E2",
        name="Intelligent Blind-Spot Awareness",
        part="pillars",
        group="Pillar 01 · Intelligent Hardware",
        hierarchy="PILLAR 01 · INTELLIGENT HARDWARE → E2 · Intelligent Blind-Spot Awareness",
        status="Future proposal",
        purpose=(
            "Model each camera's real-world effective field of view in 2D/3D site layouts, detect dynamic visual "
            "obstructions (parked trucks, stacked cargo, scaffolding), reveal new blind spots, and coordinate coverage "
            "checks with adjacent cameras."
        ),
        environments=["Warehouses and loading docks", "Multi-camera campuses & streets", "Parking garages with columns"],
        intelligence=[
            "Understand the camera's actual effective field of view vs nominal mount angle",
            "Identify physical obstructions (temporary vehicles, stacked stock, construction hoarding)",
            "Detect newly created blind spots against the site geometry model",
            "Highlight coverage gaps visually on floorplan and 3D overlays",
            "Coordinate with nearby cameras when local coverage is compromised",
        ],
        workflow=wf(
            "I: Site floorplan / 3D layout plus live or periodic reference frames per camera",
            "S: Project real visible floor/corridor polygons and compare against static clear-view baseline",
            "S: Mark occluded regions as BLIND_SPOT / COVERAGE_COMPROMISED with area & duration",
            "O: Request overlapping coverage monitoring from neighbouring cameras",
            "H: Site operator reviews coverage gap overlay and repositions obstruction or camera if required",
        ),
        technologies=["Camera FOV & depth calibration (`services/reconstruction/calibration.py` foundation)", "Dynamic occlusion masks", "Spatial infrastructure graph"],
        benefit="Prevents false confidence in multi-camera coverage by making temporary and permanent blind zones explicit.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — software currently checks recording time gaps (`coverage_analyzer.py`), not live 3D FOV geometry",
            "Never assume clear corridor state inside an occluded or blind-spot region",
        ],
        metrics=["Blind-spot polygon IoU accuracy", "Dynamic occlusion detection latency", "False-gap rate under lighting changes"],
        foundation_note="Extends `services/forensics/coverage_analyzer.py` (temporal coverage gaps) toward spatial FOV occlusion modelling.",
        keywords="blind spot fov field of view obstruction coverage gap coordination",
    ),
    innovation(
        id="E3",
        name="Camera-to-Camera Intelligence Handoff",
        part="pillars",
        group="Pillar 02 · Distributed Intelligence",
        hierarchy="PILLAR 02 · DISTRIBUTED INTELLIGENCE → E3 · Camera-to-Camera Intelligence Handoff",
        status="Future proposal",
        purpose=(
            "Coordinate authorised adjacent cameras after a relevant trigger so downstream nodes examine their own windows, "
            "align synchronised timestamps, and assemble candidate cross-camera timelines for investigator inspection."
        ),
        environments=["Corridors and street intersections", "Multi-building campuses", "Authorised gated estates"],
        intelligence=[
            "Notify neighbouring cameras automatically when a relevant zone event occurs",
            "Request targeted examination of neighbouring footage windows within plausible transit bounds",
            "Correlate anchored timestamps and object-class observations",
            "Construct connected candidate event timelines across nodes",
            "Provide linked observations and uncertainty bounds to authorised investigators",
        ],
        workflow=wf(
            "I: Trigger event observed on Camera A at anchored timestamp t0",
            "S: Query spatial topology graph for reachable neighbouring cameras within transit window [t0, t0+dt]",
            "S: Neighbouring cameras examine local buffers/streams for compatible anonymous sightings",
            "S: Construct candidate timeline edges labelled ESTIMATED / tentative association",
            "H: Authorised investigator reviews paired frames and confirms or rejects link (C7 rule)",
        ),
        technologies=["Anchored time synchronisation (`Timebase`)", "Anonymous OSNet appearance descriptors", "Spatial adjacency graph"],
        benefit="Replaces blind manual scrubbing across dozens of channels with structured, time-bounded candidate handoffs.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — live cross-camera runtime handoff is not implemented operationally",
            "Strict D8/C7 prohibition: never introduce automatic identity recognition or assert verified person identity",
            "Unsynchronised clocks require explicit offset uncertainty rather than asserting exact sequence",
        ],
        metrics=["Downstream recall within transit window", "False handoff rate", "Clock synchronisation drift tolerance"],
        foundation_note="Builds on `services/events/` clock synchronisation, `services/correlation/` OSNet proposals, and Cytoscape Evidence Graph.",
        keywords="camera to camera handoff distributed neighbour correlation timeline",
    ),
    innovation(
        id="E4",
        name="Intelligent Camera Recovery & Neighbouring-Camera Coordination",
        part="pillars",
        group="Pillar 02 · Distributed Intelligence",
        hierarchy="PILLAR 02 · DISTRIBUTED INTELLIGENCE → E4 · Intelligent Camera Recovery",
        status="Future proposal",
        purpose=(
            "Proposed coordinated response scenario when a camera is physically rotated, covered, obstructed, or otherwise "
            "compromised: detect the loss, map exposed corridors, alert monitoring personnel, engage suitable neighbours, "
            "preserve surrounding footage, and document the complete disruption timeline."
        ),
        environments=["High-risk perimeters and entry gates", "Remote yards & critical buildings", "Retail loading bays"],
        intelligence=[
            "Detect and report compromised camera (covering, rotation, sudden signal drop)",
            "Identify affected surveillance coverage area immediately from spatial map",
            "Notify authorised monitoring infrastructure cleanly as a disruption incident",
            "Request assistance from suitable neighbouring cameras (overlapping / exit-path views)",
            "Preserve relevant footage segments from available neighbouring cameras",
            "Create a structured chronological timeline of the coverage disruption and recovery",
        ],
        workflow=CAMERA_RECOVERY_SCENARIO,
        technologies=["Self-Aware camera health diagnostics", "Spatial FOV coverage graph", "Coordinated edge preservation triggers"],
        benefit="Turns single-camera physical compromise from an unseen blind interval into an audited, compensated multi-camera record.",
        safeguards=[
            "PROPOSED COORDINATED RESPONSE — not a guaranteed autonomous security mechanism",
            "Missing coverage cannot be reconstructed if no neighbouring camera sees the zone; report gap honestly",
        ],
        metrics=["Compromise-to-neighbour trigger latency", "Compensating coverage ratio", "Timeline completeness audit"],
        keywords="camera recovery rotated covered compromised neighbour coordination disruption timeline",
    ),
    innovation(
        id="E5",
        name="Autonomous Evidence Preservation Trigger",
        part="pillars",
        group="Pillar 03 · Evidence Sovereignty",
        hierarchy="PILLAR 03 · EVIDENCE SOVEREIGNTY → E5 · Autonomous Evidence Preservation Trigger",
        status="Future proposal",
        purpose=(
            "Bridge edge event detection with sovereign preservation: automatically package relevant pre-/post-event "
            "original segments, compute cryptographic hashes, initiate transfer to CSEV, and track every receipt or failure."
        ),
        environments=["Edge-enabled PROTECT deployments", "CSEV-connected sites", "Mobile or fixed NVR gateways"],
        intelligence=[
            "Identify potentially relevant events from edge detection or rule triggers",
            "Mark pre-event and post-event original footage segments without modifying source frames",
            "Generate cryptographic SHA-256 hashes immediately at segment closure",
            "Initiate selected evidence transfer toward the CSEV vault gateway",
            "Record explicit successful transfer acknowledgements vs failures in audit state",
            "Explicitly report any missing, delayed, or unpreserved footage intervals",
        ],
        workflow=wf(
            "I: Camera edge detector or operator raises high-priority preservation trigger",
            "S: Freeze pre/post ring-buffer window as original footage segment and compute SHA-256 digest",
            "S: Transmit preservation package + signed metadata toward CSEV vault gateway",
            "O: Transition status to PRESERVED only upon signed vault acknowledgement; otherwise buffer / flag UNPRESERVED",
            "H: Investigator verifies custody receipt and gap log inside TRACE-AI INVESTIGATE",
        ),
        technologies=["Edge segment ring buffer", "SHA-256 streaming hash generator", "Mutual-TLS acknowledged transfer queue"],
        benefit="Prevents crucial moments around an incident from being overwritten by routine circular recording.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — operational autonomous upload to CSEV does not exist today",
            "Strict rule: never claim evidence has been preserved unless the receiving vault confirms successful transfer",
        ],
        metrics=["Pre/post trigger capture completeness", "Receipt confirmation accuracy", "Zero silent dropped transfers"],
        foundation_note="Complements existing `CSEV-02` / `CSEV-03` cloud replication and Gatekeeper `chain_of_custody_events` tracking.",
        keywords="autonomous preservation trigger hash segment csev transfer acknowledgement",
    ),
    innovation(
        id="E6",
        name="Resilient Offline Intelligence",
        part="pillars",
        group="Pillar 04 · Resilient & Responsible Surveillance",
        hierarchy="PILLAR 04 · RESILIENT AND RESPONSIBLE SURVEILLANCE → E6 · Resilient Offline Intelligence",
        status="Future proposal",
        purpose=(
            "Keep essential on-device AI monitoring and integrity-protected local evidence buffering running reliably "
            "during network dropouts, synchronising queued records once uplink recovers while disclosing every gap."
        ),
        environments=["Rural perimeters and highways", "Sites with intermittent ISP/cellular links", "Power/network disturbance zones"],
        intelligence=[
            "Continue supported on-device AI inference locally during internet or LAN outage",
            "Temporarily buffer relevant event clips and original segments in local sealed storage",
            "Queue cryptographic metadata and segments in prioritised order for transfer",
            "Synchronise safely with back-end CSEV / TRACE-AI servers after connectivity returns",
            "Explicitly report overwritten, missing footage, and unsuccessful transfers cleanly",
        ],
        workflow=wf(
            "I: Network uplink drops while camera remains powered",
            "S: Edge node keeps running quantised detection, local rule alerts, and sealed ring-buffer storage",
            "S: Record connectivity loss duration cleanly in local health journal",
            "S: Uplink returns -> resume queued hash-verified transfer chronologically",
            "H: Operator audits synchronised segments and inspects any buffer-overflow gap disclosure",
        ),
        technologies=["On-device ring-buffer persistence", "Deterministic sync queue with retry/backoff", "SHA-256 reconciliation"],
        benefit="Eliminates total surveillance blackout during brief or deliberate internet cuts.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — current PROTECT buffers strictly in host memory (`BoundedCameraMonitor`)",
            "Locally buffered segments are never claimed stored off-site until synchronisation is acknowledged",
        ],
        metrics=["Offline inference continuity", "Reconnection catch-up throughput", "100% explicit gap reporting"],
        keywords="resilient offline connectivity loss outage buffer sync queue",
    ),
    innovation(
        id="E7",
        name="Privacy-First Intelligent CCTV",
        part="pillars",
        group="Pillar 04 · Resilient & Responsible Surveillance",
        hierarchy="PILLAR 04 · RESILIENT AND RESPONSIBLE SURVEILLANCE → E7 · Privacy-First Intelligent CCTV",
        status="Future proposal",
        purpose=(
            "Embed privacy protection by design at the camera edge through spatial privacy masking, metadata-minimal "
            "forwarding, strict role separation for raw originals, auditable access logs, and enforceable retention expiry."
        ),
        environments=["Workplaces, offices & clinics", "Schools & public transit", "Residential corridors & smart buildings"],
        intelligence=[
            "Static and dynamic privacy masking for designated sensitive areas/screens",
            "Privacy-aware local processing emitting anonymous metadata instead of raw streams by default",
            "Role-based dual-control access gate before retrieving unprotected original footage",
            "Append-only auditable evidence access trail for every clip inspection",
            "Configurable retention policies and scheduled expiry of non-incident footage",
            "Substantial reduction in unnecessary transmission of continuous raw video",
        ],
        workflow=wf(
            "I: Administrator configures private zones, retention policy, and viewing roles",
            "S: Edge camera masks designated zones and forwards anonymous event metadata by default",
            "S: Raw incident footage stays protection-sealed in local/CSEV custody store until authorised request",
            "H: Dual-control custodian approves access to unprotected footage for an approved time range",
            "O: View/export recorded permanently in append-only audit log with automatic non-case expiry",
        ),
        technologies=["Polygon privacy masks", "Customer-held key scoping", "Role-based access & DPDP-aligned retention hooks"],
        benefit="Enables proactive safety/security insights while respecting workspace, domestic, and bystander privacy.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — TRACE-AI today is a single-user local demo without RBAC (`C1`/`C3`)",
            "Do not present edge masking alone as irreversible anonymisation if unmasked originals exist under custody",
        ],
        metrics=["Masking boundary accuracy", "Bandwidth savings (% metadata vs raw)", "Audit trail completeness"],
        keywords="privacy masking local processing role access retention audit",
    ),
    innovation(
        id="E8",
        name="AGRI-FIND — Agricultural Premises, Field & Hazard Visual Intelligence",
        part="pillars",
        group="Pillar 05 · Advanced Intelligence & Human Impact",
        hierarchy="PILLAR 05 · ADVANCED INTELLIGENCE & HUMAN IMPACT → E8 · AGRI-FIND",
        status="Future proposal",
        also=["Not finalized", "Research candidate"],
        purpose=(
            "Proposed adaptation of TRACE-AI FIND visual discovery and edge safety intelligence to rural and "
            "agricultural environments — focusing on perimeter security, equipment/harvest-shed asset tracking, "
            "livestock/wildlife hazard alerts (`B17`), and irrigation/water-channel monitoring (`B18`) — while "
            "explicitly flagging unrecovered original specification details as Pending Owner Brief."
        ),
        environments=[
            "Agricultural compounds, grain storage & equipment sheds (`B17` documented link)",
            "Fenced farm perimeters, gates, and rural access tracks",
            "Irrigation channels and farm water storage (`B18` overlap)",
            "Rural food-supply collection nodes linking to community networks (`B13 FOODBRIDGE` context)",
        ],
        intelligence=[
            "Recovered cross-module scope: fixed-class & reference-photo search (`FIND`) for farm machinery, vehicles, and assets",
            "Recovered `B17` scope: reptile/snake & hazardous wildlife precautionary warnings in agricultural environments",
            "Recovered `B18` scope: visible water-channel overflow, pooling, or infrastructure leakage detection",
            "Rural low-bandwidth / offline-resilient edge camera operation with weather/glare robustness",
            "Pending Owner Brief Recovery: additional crop-stage, livestock-headcount, or farm-specific workflows not found in repo files",
        ],
        workflow=wf(
            "I: Authorised farm/perimeter camera stream or recorded clip uploaded cleanly via Gatekeeper checks",
            "S: Visual AI scans for target assets (equipment/vehicles), perimeter intrusions, wildlife hazards, or water pooling",
            "S: Compare visual alerts against physical field sensors where present (do not assume vision replaces soil/water sensors)",
            "H: Farm owner or authorised custodian verifies alert crop/clip before taking action",
            "O: Record verified sighting, hazard response, or missing coverage interval cleanly with provenance",
        ),
        technologies=[
            "Existing `TRACE-AI FIND` (`YOLO11s`, ByteTrack, reference-image similarity) adapted via domain benchmarks",
            "Physical telemetry sensor fusion (moisture, water-flow, gate contacts per `SENSOR_DIMENSIONS` policy)",
            "Edge NPU / solar-resilient offline buffering (`E6` overlap)",
        ],
        benefit="Extends visual asset search, wildlife safety, and water-hazard early warnings to agricultural sites while respecting sensor boundaries.",
        safeguards=[
            "PROPOSED FUTURE DEVELOPMENT — NO operational agricultural module is implemented in TRACE-AI",
            AGRI_RECOVERY_NOTE,
            "Never replace physical agronomy/soil/moisture telemetry with uncalibrated camera heuristics",
        ],
        metrics=[
            "Rural low-light / dust / foliage precision-recall on consented agricultural datasets",
            "False-alert rate from wildlife, windblown foliage, and glare",
            "Offline buffering & reconnect transfer integrity",
        ],
        not_finalized=[
            "Original external `AGRI-FIND` specification notes were not present in `c:\\CrimeInvestigationAI`; recover or confirm field-specific agricultural requirements with owner before engineering.",
        ],
        keywords="agri find agricultural farm asset livestock wildlife water canal rural",
    ),
]

PILLAR_BY_ID: Dict[str, Dict] = {i["id"]: i for i in [EMBEDDED_FLAGSHIP] + PILLAR_ITEMS}
