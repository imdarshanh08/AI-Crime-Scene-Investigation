"""Shared result types for the Digital Forensics Core."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Test status
COMPLETED, FAILED, SKIPPED, INCONCLUSIVE = "COMPLETED", "FAILED", "SKIPPED", "INCONCLUSIVE"

# Finding strength. Only moderate/strong findings influence the assessment;
# info/weak findings are context for the examiner.
INFO, WEAK, MODERATE, STRONG = "info", "weak", "moderate", "strong"

# Assessment outcomes
NO_ANOMALY = "NO_ANOMALY"
POTENTIAL_TAMPERING = "POTENTIAL_TAMPERING"
HIGH_CONCERN = "HIGH_CONCERN"
ASSESS_INCONCLUSIVE = "INCONCLUSIVE"

ASSESSMENT_LABELS = {
    NO_ANOMALY: "No anomaly detected",
    POTENTIAL_TAMPERING: "Potential tampering detected",
    HIGH_CONCERN: "High forensic concern",
    ASSESS_INCONCLUSIVE: "Inconclusive",
}
ASSESSMENT_MEANING = {
    NO_ANOMALY: "None of the tests found an integrity anomaly. This does not prove the video is authentic.",
    POTENTIAL_TAMPERING: "At least one technical indicator is consistent with editing. It is not proof of tampering; "
                         "the highlighted times need examination.",
    HIGH_CONCERN: "Several independent indicators point to possible editing. Detailed investigator examination is required.",
    ASSESS_INCONCLUSIVE: "The file could not be examined reliably (unsupported, corrupt or too short), so no assessment is made.",
}

TEST_TITLES = {
    "T01_hash": "SHA-256 hashing and evidence integrity",
    "T02_metadata": "Metadata examination",
    "T03_continuity": "Frame continuity",
    "T04_duplicates": "Duplicate frames and repeated sequences",
    "T05_timestamps": "Timestamp (PTS/DTS) analysis",
    "T06_compression": "Compression and encoding",
    "T07_tampering": "Tampering indicators (combined)",
    "T08_audio": "Audio forensics",
    "T09_av_sync": "Audio-video synchronisation",
    "T10_media": "Forensic media examination (frames for review)",
    "T11_coverage": "Coverage and evidence gaps",
}


@dataclass
class Finding:
    test_key: str
    kind: str
    strength: str
    explanation: str
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    frame_start: Optional[int] = None
    frame_end: Optional[int] = None
    metric_name: str = ""
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    image_path: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TestResult:
    test_key: str
    status: str
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    findings: List[Finding] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def title(self) -> str:
        return TEST_TITLES.get(self.test_key, self.test_key)


def fmt_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m):02d}:{s:05.2f}"
