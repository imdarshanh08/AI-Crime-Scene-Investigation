"""PART I — SENTINEL: ANTI-CRIME (A1-A5). Proposed future scope; nothing here is implemented."""
from ui.future_vision.model import innovation, wf

H_AC = "TRACE-AI SENTINEL → ANTI-CRIME"

ANTI_CRIME = [
    innovation(
        id="A1", name="Neighbourhood Intelligence Network (NIN)", part="anti_crime", group="Anti-Crime",
        hierarchy=f"{H_AC} → Neighbourhood intelligence", status="Future proposal",
        purpose="Connect participating, authorized CCTV systems and relevant infrastructure into a geographically aware, "
                "event-driven neighbourhood intelligence network, so that an event on one street prioritizes the relevant "
                "downstream cameras and personnel instead of broadcasting every event to everyone.",
        environments=["Gated societies and apartments", "Neighbourhood streets and junctions", "Campuses",
                       "Commercial estates and participating shops", "Multi-building premises, roads and paths"],
        intelligence=[
            "Authorized camera registration with camera-owner permissions and authorization records",
            "Camera location, mounting height, orientation, field of view, lens, resolution, time offset and status",
            "Street, junction, gate, road, building, entrance and exit topology",
            "Spatial Infrastructure Graph — persistent layout: cameras, roads, junctions, gates, zones, exits, resources",
            "Dynamic Event Graph — temporary events, alerts, time windows, verification and response actions",
            "Cross-Camera Track Graph — anonymous candidate handoffs between camera-specific tracklets",
            "Event-based propagation to relevant downstream cameras (example: 1st Street → 2nd Cross → 4th Street → 8th Street)",
            "Travel-time windows and route plausibility; camera coverage and camera health",
            "Stale-event expiry, confidence and provenance on every event and handoff",
            "Access roles, audit trails and controlled metadata sharing instead of unrestricted raw footage",
        ],
        workflow=wf(
            "I: Authorized cameras and site map (owner permission, location, orientation, FOV, status)",
            "S: Geospatial camera registration and calibration; coverage polygons and obstructions recorded",
            "S: Build the three logically distinct graphs: spatial infrastructure, dynamic event and cross-camera track",
            "I: An authorized camera detects, or an operator reports, an event in a defined zone",
            "S: Estimate plausible routes and travel-time windows; identify downstream camera candidates whose coverage intersects them",
            "S: Create a candidate handoff alert with uncertainty (PREDICTED, not observed arrival)",
            "H: Human review — confirm, reject or mark inconclusive; no identity is asserted",
            "O: Controlled, zone-specific response to authorized personnel; stale alerts expire; full audit",
        ),
        technologies=["NetworkX (existing graph foundation) for the first graph layers", "PostGIS / spatial database for "
                      "polygon and route queries where justified", "Neo4j only if scale and query patterns justify it",
                      "Camera calibration, FOV polygons and clock synchronization", "Anonymous tracklets using "
                      "appearance, direction, time and travel plausibility; anonymous Re-ID embeddings",
                      "Stable event schema: event_id, source, camera, time window, geometry/zone, status, confidence, expiry"],
        benefit="Security staff see which nearby cameras and zones matter after an event, with explicit uncertainty, "
                "instead of searching every feed or alerting every resident.",
        safeguards=["Only cameras with explicit owner or administrator authorization can join",
                    "Share reviewed event metadata and short authorized clips, not unrestricted feeds",
                    "No public resident-facing person-tracking map; no default face recognition or identity inference",
                    "A predicted route is not proof that anyone reached a downstream location",
                    "Never infer criminality from a mask, clothing, presence or ordinary movement",
                    "Keep the three graph types logically separate; a road connection is not an event relationship, "
                    "and neither proves two tracks are the same subject",
                    "Appeal and correction path for mistaken associations; purpose limitation, retention limits, "
                    "encryption, role-based access and a tamper-evident audit"],
        metrics=["Relevant-camera selection precision and candidate-camera recall", "Cross-camera handoff precision/"
                 "recall, false associations and ambiguous rate", "Propagation and alert latency; stale-alert rate",
                 "Calibration error and coverage-map accuracy (day/night, obstructions)", "Clock-drift tolerance",
                 "Operator comprehension of uncertainty", "Privacy and data-sharing audit completeness"],
        foundation_note="Builds on the existing NetworkX evidence graph, Cytoscape.js viewer and anonymous camera-specific "
                        "track IDs. GIS, multi-site registration and propagation do not exist yet.",
        extra_sections=[("Example alert wording (Appendix A.6)", [
            "Unsafe: “The criminal is coming to 8th Street.”",
            "Safer: “A person/object associated with the earlier event may be approaching this camera zone; candidate "
            "match, not verified. Please review Camera 8.”"])],
        keywords="nin geospatial camera network handoff route propagation neighbourhood society",
    ),
    innovation(
        id="A2", name="Personal Asset & Vehicle Protection", part="anti_crime", group="Anti-Crime",
        hierarchy=f"{H_AC} → Personal assets", status="Future proposal",
        purpose="Protect registered personal assets such as parked vehicles and bikes with temporary, understandable "
                "protection rules expressed in natural language or voice, and graduated alerts when meaningful "
                "unauthorized interaction is observed.",
        environments=["Homes and apartment parking", "Streetside parking", "Gated communities and vehicle parks",
                      "Offices and campuses", "Private compounds and small businesses"],
        intelligence=[
            "Natural-language or voice rules, e.g. “Protect my parked bike until I touch it again. If someone else "
            "touches it, notify me.”",
            "Asset registration; location and camera-zone association; owner identity/authorization configuration",
            "Arming time and expiry; owner pause and disarm; authorized exceptions",
            "Strict Protection — owner-only",
            "Authorized-User Protection — explicitly registered trusted users",
            "Distinct stages: approach, contact, attempted unlocking or tampering, attempted movement, actual movement",
            "Optional tilt, vibration, ignition, lock and movement sensors for corroboration",
            "Graduated alerts and reviewable alert history",
        ],
        workflow=wf(
            "I: Owner defines the protection rule by voice or text",
            "S: Convert the instruction into a structured temporary rule; validate asset, location, camera zone and authorized users",
            "S: Arm the rule and record exceptions and expiry",
            "S: Camera and optional sensors observe approach, contact, tampering and movement as separate stages",
            "S: Classify the interaction stage and confidence; create a graduated, evidence-backed alert",
            "O: Notify the owner",
            "H: Owner reviews, responds, pauses or disarms; the rule expires on schedule",
        ),
        technologies=["Language parsing of owner instructions", "Object detection and tracking (YOLO/ByteTrack "
                      "baselines)", "Optional vibration, tilt, ignition, lock and movement sensors", "Asset–zone–time registry"],
        benefit="A short, owner-defined protection window for a specific asset, with alerts that distinguish a passer-by "
                "from contact, tampering or movement.",
        safeguards=["Ordinary CCTV cannot prove ownership or theft; touch is not automatically theft",
                    "Strict and Authorized-User modes are user-defined; support exceptions, pause and expiry",
                    "No identity claims about the person interacting with the asset"],
        metrics=["Missed tampering and detection recall", "False alerts per asset-hour", "Time-to-alert",
                 "Authorized-user false alarms and exception accuracy", "Stage-classification accuracy",
                 "Sensor–camera agreement"],
        not_finalized=["“Normal Monitoring” was discussed as a possible third mode (report configured unusual activity "
                       "without owner-only restrictions). It is NOT finalized and is not an approved feature."],
        keywords="bike vehicle parked asset owner rule strict authorized user tamper",
    ),
    innovation(
        id="A3", name="Warehouse & Enterprise Asset Protection", part="anti_crime", group="Anti-Crime",
        hierarchy=f"{H_AC} → Enterprise", status="Future proposal",
        purpose="Protect inventory, goods, machinery and restricted zones by correlating video intelligence with business "
                "context — inventory, RFID/barcode, access control and approved telemetry — so normal logistics is "
                "separated from suspicious exceptions.",
        environments=["Warehouses and distribution centres", "Factories and industrial campuses", "Loading docks and "
                      "logistics yards", "Retail stockrooms and storage rooms", "Equipment yards"],
        intelligence=["Inventory protection; goods and machinery monitoring", "Storage-zone and restricted-area monitoring",
                      "Loading dock intelligence", "After-hours movement and possible unauthorized removal",
                      "Tampering", "RFID/barcode and access-control integration", "Approved sensor and machine telemetry",
                      "Normal logistics versus suspicious exceptions", "Human verification and incident audit"],
        workflow=wf(
            "I: Register assets, inventory, zones, cameras, roles and shift schedules",
            "S: Connect CCTV, inventory, RFID/barcode and access-control events",
            "S: Correlate observed movement with authorization, zone and time permissions",
            "S: Flag unusual activity as an evidence-backed exception",
            "H: Supervisor reviews and records the outcome",
            "O: Response, inventory/incident update and audit",
        ),
        technologies=["Detection, tracking and action recognition", "RFID/barcodes, inventory systems and access control",
                      "Weight sensors and machine telemetry", "ERP/BMS through secure, approved interfaces only"],
        benefit="Exceptions are raised against authorization records rather than against people simply being present.",
        safeguards=["Worker movement is not inherently suspicious; permissions and shifts matter",
                    "No covert profiling and no automatic discipline from unvalidated outputs",
                    "Preserve footage and audit every access; integrations depend on authorized enterprise systems"],
        metrics=["Unauthorized-removal recall", "False alerts per shift", "Inventory discrepancy precision and "
                 "reconciliation rate", "Correlation accuracy", "Event-to-review and resolution time"],
        keywords="warehouse inventory rfid barcode loading dock enterprise machinery",
    ),
    innovation(
        id="A4", name="Shared Security Intelligence Network", part="anti_crime", group="Anti-Crime",
        hierarchy=f"{H_AC} → Participating-site intelligence", status="Future proposal",
        purpose="Let participating organizations share verified, human-reviewed security intelligence — incident metadata, "
                "patterns and tested model updates — without pooling unrestricted CCTV footage. Distinct from NIN: NIN "
                "routes events geographically between cameras; this network shares verified intelligence between sites.",
        environments=["Participating societies", "Retail and commercial premises", "Warehouses", "Campuses",
                      "Authorized security operators"],
        intelligence=["Participating authorized sites", "Verified incident metadata and expert labels",
                      "Human-reviewed incident taxonomy", "Approved training examples and hard negatives",
                      "Privacy and quality checks", "Controlled pattern/indicator sharing",
                      "Tested model updates with local validation before deployment",
                      "Poisoning, leakage and profiling safeguards"],
        workflow=wf(
            "I: Participating site submits a candidate incident with provenance",
            "H: Reviewer verifies and labels the supported evidence",
            "S: Privacy, quality and permission checks; minimize identifying and raw data",
            "S: Extract generalizable patterns and hard negatives; test the update on held-out multi-site data",
            "H: Approve a versioned intelligence or model update with rollback",
            "O: Distribute under site permissions; local validation before use; monitor drift and false alarms",
        ),
        technologies=["Federated or governed learning options", "Privacy aggregation", "Versioned datasets and model "
                      "registry", "Signed updates with rollback", "Common incident taxonomy"],
        benefit="Sites benefit from each other's verified experience while keeping local configuration and raw footage local.",
        safeguards=["No unrestricted raw CCTV sharing by default; verified, lawful, purpose-limited data only",
                    "Guard against poisoning, fabricated reports, bias, drift and over-generalization",
                    "No unreviewed cross-site accusations; global learning stays separate from local site settings",
                    "Opt-in and withdrawal for participating sites"],
        metrics=["Label quality", "Cross-site generalization", "False positive/negative changes after an update",
                 "Privacy leakage incidents", "Poisoning resistance and rollback success", "Drift", "False transfer rate"],
        not_finalized=["A recurring subscription or contribution-based business model is an idea only, not a decision.",
                       "Governance, participating-site agreements, privacy model and update distribution remain to be designed."],
        keywords="shared intelligence participating sites federated subscription verified incidents",
    ),
    innovation(
        id="A5", name="Crime-Pattern & Incident Correlation", part="anti_crime", group="Anti-Crime",
        hierarchy=f"{H_AC} → Incident correlation", status="Future proposal",
        purpose="Help authorized reviewers connect observable events and patterns across time and locations — without "
                "turning correlation into an accusation.",
        environments=["Neighbourhoods", "Multi-site organizations", "Investigative teams"],
        intelligence=["Incident taxonomy: theft attempts, forced entry, vandalism, vehicle tampering and locally relevant events",
                      "Repeated incident patterns and modus-operandi comparison", "Time and geographical correlation",
                      "Supporting, contradictory and missing evidence", "Candidate links between incidents",
                      "Human investigator review"],
        workflow=wf(
            "I: Observed event with source, time, place and camera coverage",
            "S: Normalize incident attributes to the shared taxonomy",
            "S: Compare time, location, object and event-sequence patterns",
            "S: Present candidate links together with counter-evidence and missing evidence",
            "H: Investigator reviews and confirms or rejects each link",
            "O: Decision recorded with provenance; rejected links preserved",
        ),
        technologies=["Evidence Graph (NetworkX) with contradiction and review states", "Common event schema",
                      "Temporal and spatial similarity measures"],
        benefit="Repeated patterns become visible to reviewers along with the evidence that argues against them.",
        safeguards=["Never declare guilt or criminality from correlation", "Correlation does not establish identity or intent",
                    "Depends on reliable event labelling and provenance"],
        metrics=["Candidate-link precision", "Missed-link rate", "Reviewer acceptance", "Contradiction surfacing"],
        foundation_note="Related existing foundations: evidence-graph contradictions, review states and the hypothesis lab.",
        keywords="crime pattern modus operandi correlation incidents vandalism forced entry",
    ),
]
