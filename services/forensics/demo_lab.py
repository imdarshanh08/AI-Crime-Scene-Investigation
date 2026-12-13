"""TRACE-AI Digital Forensics Demonstration Lab service.

Builds, imports, examines, compares, and persists a permanent Digital Forensics
Demonstration Evidence Collection anchored at the real Windows Desktop folder
``TRACE_AI_FORENSICS_JURY_DEMO`` (overrideable via ``TRACE_AI_DEMO_LAB_DIR`` for
isolated tests) and wired idempotently to TRACE-AI's existing SQLite storage
and forensic engines without schema changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import core.config as cfg
from core.config import AUDIO_TYPES, IMAGE_TYPES, VIDEO_TYPES, get_logger
from services.forensics.findings import ASSESSMENT_LABELS, TEST_TITLES
from services.gatekeeper.gatekeeper import (
    authorize_operation,
    get_lifecycle_state,
    record_custody_event,
    register_evidence_lifecycle,
    transition_lifecycle,
)
from services.media.intake import ingest_evidence
from storage import db_manager, forensic_store

log = get_logger("forensics_demo_lab")

DEMO_LAB_ENV_VAR = "TRACE_AI_DEMO_LAB_DIR"
DEFAULT_DEMO_DIR_NAME = "TRACE_AI_FORENSICS_JURY_DEMO"
LICENCES_DIR_NAME = "05_DATASET_SOURCES_AND_LICENCES"
SUBFOLDERS = ("Original_Evidence", "Altered_Evidence", "Results", "Manifest")

EXTRA_VIDEO_EXTS = ("webm", "mpg", "mpeg", "m4v")
MEDIA_EXTS: Dict[str, Tuple[str, ...]] = {
    "CCTV": tuple(f".{e.lower()}" for e in (*VIDEO_TYPES, *EXTRA_VIDEO_EXTS)),
    "Audio": tuple(f".{e.lower()}" for e in AUDIO_TYPES),
    "Photo": tuple(f".{e.lower()}" for e in IMAGE_TYPES),
}

FORENSIC_PRINCIPLES = [
    "TRACE-AI reports technical forensic indicators and observations; it never determines guilt, intent, or legal authenticity.",
    "No anomaly detected means none of the implemented screening tests triggered an indicator — it does not prove an original file is authentic.",
    "A different SHA-256 hash between two files proves only that their bytes differ; re-encoding or metadata export changes hashes without indicating tampering.",
    "Container creation_time and EXIF tags are self-reported metadata, not cryptographically verified capture time or device identity.",
    "Audio event labels and image ELA/noise maps are advisory screening aids requiring examiner verification.",
]


@dataclass(frozen=True)
class DemoCaseSpec:
    case_id: str
    folder_name: str
    category_dir: str
    category_label: str
    title: str
    modality: str          # "CCTV" | "Audio" | "Photo" | "MULTIMODAL"
    intake_modality: str   # "CCTV" | "Audio" | "Photo"
    manipulation_type: str
    expected_indicators: Tuple[str, ...]
    description: str


DEMO_CASE_SPECS: Tuple[DemoCaseSpec, ...] = (
    DemoCaseSpec(
        case_id="DEMO-DF-CASE01",
        folder_name="CASE_01_SEGMENT_REMOVAL",
        category_dir="01_VIDEO_FORENSICS",
        category_label="01 Video Forensics",
        title="Case 01 — CCTV Segment Removal",
        modality="CCTV",
        intake_modality="CCTV",
        manipulation_type="segment_removal",
        expected_indicators=("T05_timestamps:PRESENTATION_GAP", "T07_tampering"),
        description="Removal of a 6.0 s segment from genuine outdoor VIRAT CCTV footage preserving downstream timestamps.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE02",
        folder_name="CASE_02_FRAME_DUPLICATION",
        category_dir="01_VIDEO_FORENSICS",
        category_label="01 Video Forensics",
        title="Case 02 — Moving Frame Sequence Duplication",
        modality="CCTV",
        intake_modality="CCTV",
        manipulation_type="frame_duplication",
        expected_indicators=("T04_duplicates:REPEATED_SEQUENCE",),
        description="Replication of an earlier pedestrian movement sequence pasted over a later window to simulate replay concealment.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE03",
        folder_name="CASE_03_REENCODING",
        category_dir="01_VIDEO_FORENSICS",
        category_label="01 Video Forensics",
        title="Case 03 — Plain Video Re-Encoding (Negative Control)",
        modality="CCTV",
        intake_modality="CCTV",
        manipulation_type="reencoding",
        expected_indicators=("NO_ANOMALY",),
        description="Benign CRF-23 H.264 re-encoding with zero frame edits. Tests whether TRACE-AI avoids false tampering claims when hashes change.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE04",
        folder_name="CASE_04_TIMESTAMP_MANIPULATION",
        category_dir="01_VIDEO_FORENSICS",
        category_label="01 Video Forensics",
        title="Case 04 — Packet Timestamp Gap & Metadata Shift",
        modality="CCTV",
        intake_modality="CCTV",
        manipulation_type="timestamp_manipulation",
        expected_indicators=("T05_timestamps:PRESENTATION_GAP", "T11_coverage"),
        description="Injected packet PTS/DTS timeline discontinuity plus altered container creation_time tag.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE05",
        folder_name="CASE_05_AUDIO_REMOVAL",
        category_dir="02_AUDIO_FORENSICS",
        category_label="02 Audio Forensics",
        title="Case 05 — Interior Audio Dropout / Muting",
        modality="Audio",
        intake_modality="Audio",
        manipulation_type="audio_removal",
        expected_indicators=("digital_silence:DIGITAL_SILENCE_RUN",),
        description="Precision muting of a spoken segment to exact digital zeros inside a genuine room-microphone recording.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE06",
        folder_name="CASE_06_AUDIO_SPLICE",
        category_dir="02_AUDIO_FORENSICS",
        category_label="02 Audio Forensics",
        title="Case 06 — Cross-Source Audio Splice & Duplication",
        modality="Audio",
        intake_modality="Audio",
        manipulation_type="audio_splice",
        expected_indicators=("noise_floor:NOISE_FLOOR_STEP", "spectral:SPECTRAL_SHAPE_CHANGE", "duplicate:DUPLICATED_SEGMENT"),
        description="Insertion of studio speech from a second corpus plus duplicated segment inside a far-field room recording.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE07",
        folder_name="CASE_07_NOISE_MANIPULATION",
        category_dir="02_AUDIO_FORENSICS",
        category_label="02 Audio Forensics",
        title="Case 07 — Localized Ambient Noise Floor Injection",
        modality="Audio",
        intake_modality="Audio",
        manipulation_type="noise_manipulation",
        expected_indicators=("noise_floor:NOISE_FLOOR_STEP",),
        description="Localized noise-floor elevation across a contiguous window of real acoustic ambience, plus acoustic spectrogram delta.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE08",
        folder_name="CASE_08_IMAGE_EDITING",
        category_dir="03_IMAGE_FORENSICS",
        category_label="03 Image Forensics",
        title="Case 08 — Scene Region Editing & Recompression",
        modality="Photo",
        intake_modality="Photo",
        manipulation_type="image_editing",
        expected_indicators=("SOFTWARE_TAG_PRESENT", "ELA_HEATMAP_DELTA"),
        description="Localized object/patch copy-move & blur edit re-saved at altered JPEG quality to inspect ELA, noise variance, and Q-tables.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE09",
        folder_name="CASE_09_METADATA_MANIPULATION",
        category_dir="03_IMAGE_FORENSICS",
        category_label="03 Image Forensics",
        title="Case 09 — EXIF Camera Metadata Spoofing",
        modality="Photo",
        intake_modality="Photo",
        manipulation_type="metadata_manipulation",
        expected_indicators=("SOFTWARE_TAG_PRESENT", "EXIF_FIELD_DIFF"),
        description="Modification of camera Make, Model, DateTime, and Software EXIF headers on a DSLR surveillance photograph.",
    ),
    DemoCaseSpec(
        case_id="DEMO-DF-CASE10",
        folder_name="CASE_10_VIDEO_AUDIO_COMBINED",
        category_dir="04_MULTIMODAL_FORENSICS",
        category_label="04 Multimodal Forensics",
        title="Case 10 — Combined Video Edit & Audio Desynchronisation",
        modality="MULTIMODAL",
        intake_modality="CCTV",
        manipulation_type="video_audio_combined",
        expected_indicators=("T03_continuity:CONTINUITY_DISCONTINUITY", "T09_av_sync:AV_START_OFFSET", "T08_audio"),
        description="Joint moving-segment removal and audio-stream timing shift on a native audio-video street recording.",
    ),
)

_CASE_BY_ID: Dict[str, DemoCaseSpec] = {c.case_id: c for c in DEMO_CASE_SPECS}
_CASE_BY_FOLDER: Dict[str, DemoCaseSpec] = {c.folder_name: c for c in DEMO_CASE_SPECS}


# ---------------------------------------------------------------------------
# Path resolution & atomic IO
# ---------------------------------------------------------------------------

def _windows_desktop_dir() -> Path:
    """Resolve real Windows Desktop path (supporting OneDrive folder redirection)."""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "Desktop")
                expanded = Path(os.path.expandvars(str(val)))
                if str(expanded).strip():
                    return expanded
        except Exception:
            pass
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf) == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Desktop"


def resolve_demo_lab_root(root_override: Optional[str | Path] = None) -> Path:
    """Return the master Desktop demonstration root (or env/test override)."""
    if root_override is not None and str(root_override).strip():
        return Path(root_override)
    env_val = (os.environ.get(DEMO_LAB_ENV_VAR) or "").strip()
    if env_val:
        return Path(env_val)
    return _windows_desktop_dir() / DEFAULT_DEMO_DIR_NAME


def list_demo_cases(category: Optional[str] = None) -> List[DemoCaseSpec]:
    if not category:
        return list(DEMO_CASE_SPECS)
    return [c for c in DEMO_CASE_SPECS if c.category_dir == category or c.category_label == category]


def get_case_spec(case_id_or_folder: str) -> DemoCaseSpec:
    key = (case_id_or_folder or "").strip()
    if key in _CASE_BY_ID:
        return _CASE_BY_ID[key]
    if key in _CASE_BY_FOLDER:
        return _CASE_BY_FOLDER[key]
    raise ValueError(f"Unknown demo forensic case: '{case_id_or_folder}'")


def case_dir_path(spec: DemoCaseSpec, root_override: Optional[str | Path] = None) -> Path:
    return resolve_demo_lab_root(root_override) / spec.category_dir / spec.folder_name


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _pick_media_file(folder: Path, modality: str) -> Optional[Path]:
    if not folder.is_dir():
        return None
    allowed = MEDIA_EXTS.get(modality, ())
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in allowed
    )
    if files:
        return files[0]
    fallback = sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() not in (".json", ".md", ".txt", ".csv", ".pdf")
    )
    return fallback[0] if fallback else None


def ensure_demo_lab_structure(
    root_override: Optional[str | Path] = None,
    write_default_manifests: bool = True,
) -> Dict[str, Any]:
    """Create the Desktop demonstration folder tree without overwriting existing manifests or media."""
    root = resolve_demo_lab_root(root_override)
    root.mkdir(parents=True, exist_ok=True)
    (root / LICENCES_DIR_NAME).mkdir(parents=True, exist_ok=True)
    created_cases: List[str] = []
    for spec in DEMO_CASE_SPECS:
        cdir = case_dir_path(spec, root)
        for sub in SUBFOLDERS:
            (cdir / sub).mkdir(parents=True, exist_ok=True)
        mpath = cdir / "Manifest" / "case_manifest.json"
        if write_default_manifests and not mpath.exists():
            _atomic_write_json(
                mpath,
                {
                    "case_id": spec.case_id,
                    "folder_name": spec.folder_name,
                    "category_dir": spec.category_dir,
                    "title": spec.title,
                    "modality": spec.modality,
                    "manipulation_type": spec.manipulation_type,
                    "expected_indicators": list(spec.expected_indicators),
                    "description": spec.description,
                    "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                },
            )
        created_cases.append(spec.case_id)
    return {
        "root": str(root),
        "cases": created_cases,
        "licences_dir": str(root / LICENCES_DIR_NAME),
    }


def load_case_manifest(case_id_or_folder: str, root_override: Optional[str | Path] = None) -> Dict[str, Any]:
    spec = get_case_spec(case_id_or_folder)
    cdir = case_dir_path(spec, root_override)
    data = _safe_read_json(cdir / "Manifest" / "case_manifest.json") or {}
    merged = {
        "case_id": spec.case_id,
        "folder_name": spec.folder_name,
        "category_dir": spec.category_dir,
        "category_label": spec.category_label,
        "title": spec.title,
        "modality": spec.modality,
        "intake_modality": spec.intake_modality,
        "manipulation_type": spec.manipulation_type,
        "expected_indicators": list(spec.expected_indicators),
        "description": spec.description,
    }
    merged.update(data)
    return merged


def _remap_legacy_c_path(val: Any) -> Any:
    if isinstance(val, str):
        for prefix in ("C:\\CrimeInvestigationAI\\", "c:\\CrimeInvestigationAI\\", "C:/CrimeInvestigationAI/", "c:/CrimeInvestigationAI/"):
            if val.startswith(prefix):
                rel = val[len(prefix):].replace("\\", "/")
                cand = cfg.ROOT / rel
                if cand.exists() or not Path(val).exists():
                    return str(cand)
        return val
    if isinstance(val, list):
        return [_remap_legacy_c_path(v) for v in val]
    if isinstance(val, dict):
        return {k: _remap_legacy_c_path(v) for k, v in val.items()}
    return val


def load_comparison_snapshot(
    case_id_or_folder: str,
    root_override: Optional[str | Path] = None,
) -> Optional[Dict[str, Any]]:
    spec = get_case_spec(case_id_or_folder)
    cdir = case_dir_path(spec, root_override)
    data = _safe_read_json(cdir / "Results" / "comparison_result.json")
    return _remap_legacy_c_path(data) if data is not None else None


def list_licence_files(root_override: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    lic_dir = resolve_demo_lab_root(root_override) / LICENCES_DIR_NAME
    if not lic_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(lic_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            text = ""
            if p.suffix.lower() in (".md", ".txt", ".json", ".csv"):
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    text = ""
            out.append({"name": p.name, "path": str(p), "size_bytes": p.stat().st_size, "content": text})
    return out


def inspect_case_folder(case_id_or_folder: str, root_override: Optional[str | Path] = None) -> Dict[str, Any]:
    spec = get_case_spec(case_id_or_folder)
    cdir = case_dir_path(spec, root_override)
    orig = _pick_media_file(cdir / "Original_Evidence", spec.intake_modality)
    alt = _pick_media_file(cdir / "Altered_Evidence", spec.intake_modality)
    snap = load_comparison_snapshot(spec.case_id, root_override)
    inv = db_manager.get_investigation(spec.case_id)
    pdfs = sorted(str(p) for p in (cdir / "Results").glob("*.pdf")) if (cdir / "Results").is_dir() else []
    return {
        "spec": spec,
        "case_dir": str(cdir),
        "original_file": str(orig) if orig else None,
        "altered_file": str(alt) if alt else None,
        "has_pair": bool(orig and alt),
        "has_snapshot": snap is not None,
        "db_registered": inv is not None,
        "result_pdfs": pdfs,
        "manifest": load_case_manifest(spec.case_id, root_override),
    }


# ---------------------------------------------------------------------------
# Idempotent database & Gatekeeper integration
# ---------------------------------------------------------------------------

def ensure_demo_investigation(
    case_id_or_folder: str,
    lead_investigator: str = "Demo Lab Operator (self-declared)",
) -> Dict[str, Any]:
    """Return existing deterministic demo investigation row or create it once."""
    spec = get_case_spec(case_id_or_folder)
    existing = db_manager.get_investigation(spec.case_id)
    if existing:
        return existing
    return db_manager.create_investigation(
        title=f"[Forensics Demo] {spec.title}",
        case_number=spec.folder_name,
        lead_investigator=lead_investigator,
        description=spec.description,
        investigation_id=spec.case_id,
        status="Active",
    )


def import_case_evidence(
    case_id_or_folder: str,
    root_override: Optional[str | Path] = None,
    actor: str = "Demo Lab Operator",
) -> Dict[str, Any]:
    """Idempotently register Original_Evidence and Altered_Evidence into persistent TRACE-AI storage."""
    spec = get_case_spec(case_id_or_folder)
    cdir = case_dir_path(spec, root_override)
    orig = _pick_media_file(cdir / "Original_Evidence", spec.intake_modality)
    alt = _pick_media_file(cdir / "Altered_Evidence", spec.intake_modality)
    if not orig or not alt:
        missing = [r for r, f in (("Original_Evidence", orig), ("Altered_Evidence", alt)) if not f]
        raise FileNotFoundError(f"{spec.folder_name}: missing media file(s) in {', '.join(missing)}.")

    inv = ensure_demo_investigation(spec.case_id, lead_investigator=f"{actor} (self-declared)")
    orig_sha = compute_sha256(orig)
    alt_sha = compute_sha256(alt)
    warnings: List[str] = []
    if orig_sha == alt_sha:
        warnings.append("Original and Altered files currently have identical SHA-256 hashes.")

    r_orig = ingest_evidence(
        orig,
        spec.intake_modality,
        route="DEMO_LAB_IMPORT",
        case_id=spec.case_id,
        origin_ref=f"{spec.folder_name}/Original_Evidence/{orig.name}",
        store="copy",
        device_prefix="ORIG",
        source_name=f"ORIGINAL · {orig.name}",
        queue_examination=False,
        actor=actor,
    )
    if r_orig.source is None:
        raise RuntimeError(f"Failed to register Original evidence {orig.name}: {r_orig.message}")

    r_alt = ingest_evidence(
        alt,
        spec.intake_modality,
        route="DEMO_LAB_IMPORT",
        case_id=spec.case_id,
        origin_ref=f"{spec.folder_name}/Altered_Evidence/{alt.name}",
        store="copy",
        device_prefix="ALT",
        source_name=f"ALTERED · {alt.name}",
        queue_examination=False,
        actor=actor,
    )
    if r_alt.source is None:
        raise RuntimeError(f"Failed to register Altered evidence {alt.name}: {r_alt.message}")

    manifest = load_case_manifest(spec.case_id, root_override)
    manifest.update({
        "investigation_id": inv["investigation_id"],
        "original_file": str(orig),
        "original_sha256": orig_sha,
        "original_source_id": r_orig.source["source_id"],
        "altered_file": str(alt),
        "altered_sha256": alt_sha,
        "altered_source_id": r_alt.source["source_id"],
        "last_imported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    _atomic_write_json(cdir / "Manifest" / "case_manifest.json", manifest)

    return {
        "case_id": spec.case_id,
        "investigation": inv,
        "original": {"source": r_orig.source, "status": r_orig.status, "sha256": orig_sha, "path": str(orig)},
        "altered": {"source": r_alt.source, "status": r_alt.status, "sha256": alt_sha, "path": str(alt)},
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Modality forensic execution helpers (using real existing TRACE-AI engines)
# ---------------------------------------------------------------------------

def _advance_lifecycle_safely(source_id: str, case_id: str, sha256: str, target_state: str, reason: str) -> None:
    lc = get_lifecycle_state(source_id)
    if lc is None:
        register_evidence_lifecycle(source_id, case_id, sha256, target_state, reason)
        return
    if lc.get("state") == target_state:
        return
    try:
        transition_lifecycle(source_id, target_state, reason)
    except ValueError:
        # E.g. CLEARED_FOR_PROCESSING -> EXAMINING -> target_state if needed
        try:
            if lc.get("state") != "EXAMINING":
                transition_lifecycle(source_id, "EXAMINING", reason)
            if target_state != "EXAMINING":
                transition_lifecycle(source_id, target_state, reason)
        except ValueError:
            pass


def _run_video_exam_for_source(
    src: Dict[str, Any],
    case_id: str,
    actor: str,
    classify_audio: bool = True,
    force_reexamine: bool = False,
) -> Dict[str, Any]:
    from services.forensics import examination as FX

    source_id = src["source_id"]
    file_path = Path(src["file_path"])
    expected_sha = src.get("sha256_hash") or compute_sha256(file_path)

    dec = authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id, strict_forensic_clearance=False)
    if not dec.allowed:
        return {
            "modality": "CCTV",
            "source_id": source_id,
            "sha256": expected_sha,
            "assessment": "INCONCLUSIVE",
            "assessment_label": ASSESSMENT_LABELS["INCONCLUSIVE"],
            "reason": dec.reason,
            "hash_status": "MISMATCH" if "mismatch" in dec.reason.lower() else "UNKNOWN",
            "tests": [],
            "findings": [],
            "exam_id": None,
            "metadata": {},
            "review_images": [],
        }

    prev = None if force_reexamine else forensic_store.latest_for_hash(expected_sha)
    if prev and prev.get("status") == "COMPLETED":
        exam_id = prev["exam_id"]
    else:
        exam_id = f"FX-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        exam_dir = cfg.OUTPUT_DIR / "forensics" / exam_id
        _advance_lifecycle_safely(source_id, case_id, expected_sha, "EXAMINING", f"Demo Lab video examination ({actor})")
        forensic_store.create_examination({
            "exam_id": exam_id,
            "batch_id": f"DEMO-{case_id}",
            "context": "INVESTIGATE",
            "context_ref": src.get("camera_id") or source_id,
            "is_simulation": 0,
            "file_name": src.get("source_name") or file_path.name,
            "file_path": str(file_path),
            "file_size_bytes": file_path.stat().st_size,
            "sha256_at_intake": expected_sha,
            "status": "RUNNING",
            "stage": "Running",
            "progress": 0.1,
            "engine_version": FX.ENGINE_VERSION,
        })
        res = FX.run_tests(
            str(file_path),
            exam_dir,
            classify_audio=classify_audio,
            verified_recording_start=src.get("recorded_start") or "",
        )
        sha_after = FX.sha256_file(str(file_path))
        hash_res, hash_stat = FX._hash_test(expected_sha, sha_after, expected_sha)
        all_fx_tests = [hash_res] + list(res.get("tests", []))
        forensic_store.save_results(
            exam_id,
            all_fx_tests,
            res.get("assessment", "INCONCLUSIVE"),
            res.get("reason", ""),
            FX._summary(res),
            sha_after,
            hash_stat,
        )
        outcome = res.get("assessment", "INCONCLUSIVE")
        target_state = "REVIEW_REQUIRED" if outcome in ("POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE") else "CLEARED_FOR_PROCESSING"
        _advance_lifecycle_safely(source_id, case_id, sha_after, target_state, f"Video assessment: {outcome}")

    ex = forensic_store.get_examination(exam_id) or {}
    test_rows = forensic_store.get_tests(exam_id)
    findings_df = forensic_store.get_findings(exam_id)
    findings_list = findings_df.to_dict("records") if not findings_df.empty else []
    meta_test = next((t.get("metrics", {}) for t in test_rows if t.get("test_key") == "T02_metadata"), {})
    audio_test = next((t.get("metrics", {}) for t in test_rows if t.get("test_key") == "T08_audio"), {})
    review_imgs = [
        {"kind": f.get("kind"), "t_start": f.get("t_start"), "strength": f.get("strength"), "path": f.get("image_path")}
        for f in findings_list
        if f.get("image_path") and Path(str(f.get("image_path"))).is_file()
    ]
    return {
        "modality": "CCTV",
        "source_id": source_id,
        "file_name": Path(str(src.get("file_path") or file_path)).name,
        "sha256": expected_sha,
        "sha256_verified": ex.get("sha256_verified") or expected_sha,
        "hash_status": ex.get("hash_status") or "MATCH",
        "exam_id": exam_id,
        "assessment": ex.get("assessment") or "INCONCLUSIVE",
        "assessment_label": ASSESSMENT_LABELS.get(ex.get("assessment") or "INCONCLUSIVE", "Inconclusive"),
        "reason": ex.get("assessment_reason") or "",
        "findings_count": int(ex.get("findings_count") or 0),
        "tests": [
            {
                "test_key": t.get("test_key"),
                "title": TEST_TITLES.get(t.get("test_key"), t.get("title")),
                "status": t.get("status"),
                "summary": t.get("summary"),
                "metrics": t.get("metrics", {}),
            }
            for t in test_rows
        ],
        "findings": findings_list,
        "metadata": meta_test,
        "spectrogram_path": audio_test.get("spectrogram") or "",
        "review_images": review_imgs,
    }


def _run_audio_exam_for_source(
    src: Dict[str, Any],
    case_id: str,
    use_vad: bool = True,
    force_reexamine: bool = False,
) -> Dict[str, Any]:
    from services.audio.acoustic_forensics import run_acoustic_forensic_audit
    from services.forensics import audio_examination

    source_id = src["source_id"]
    file_path = str(src["file_path"])
    expected_sha = src.get("sha256_hash") or compute_sha256(file_path)

    dec = authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id, strict_forensic_clearance=False)
    if not dec.allowed:
        return {
            "modality": "Audio",
            "source_id": source_id,
            "file_name": Path(file_path).name,
            "sha256": expected_sha,
            "hash_status": "MISMATCH" if "mismatch" in dec.reason.lower() else "UNKNOWN",
            "exam_id": None,
            "assessment": "INCONCLUSIVE",
            "assessment_label": ASSESSMENT_LABELS["INCONCLUSIVE"],
            "reason": dec.reason,
            "findings_count": 0,
            "checks": {},
            "findings": [],
            "metadata": {},
            "not_available": [],
            "limitations": [dec.reason],
            "acoustic": {},
            "waveform_path": "",
            "spectrogram_path": "",
        }

    existing_events = db_manager.get_acoustic_events(source_id=source_id, investigation_id=case_id)
    if force_reexamine or not existing_events:
        acoustic = run_acoustic_forensic_audit(file_path, source_id, investigation_id=case_id)
    else:
        from services.audio.acoustic_forensics import extract_audio_metadata, extract_audio_waveform
        import numpy as np
        audio_meta = extract_audio_metadata(file_path)
        wav, sr = extract_audio_waveform(file_path, target_sr=16000)
        if len(wav):
            clipping_ratio = round(int(np.sum(np.abs(wav) >= 0.98)) / len(wav), 6)
            win = max(1, int(sr * 0.1))
            num_w = len(wav) // win
            silence_w, discont, prev_rms = 0, 0, None
            for idx in range(num_w):
                seg = wav[idx * win : (idx + 1) * win]
                r = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
                if r < 0.003:
                    silence_w += 1
                if prev_rms is not None and abs(r - prev_rms) > 0.25 and (r < 0.002 or prev_rms < 0.002):
                    discont += 1
                prev_rms = r
            spec_p = cfg.ACOUSTIC_DIR / f"{source_id}_spectrogram.png"
            wave_p = cfg.ACOUSTIC_DIR / f"{source_id}_waveform.png"
            if not spec_p.is_file() or not wave_p.is_file():
                acoustic = run_acoustic_forensic_audit(file_path, source_id, investigation_id=case_id)
            else:
                acoustic = {
                    "source_id": source_id,
                    "has_audio": True,
                    "metadata": audio_meta,
                    "duration_sec": round(len(wav) / sr, 2),
                    "clipping_ratio": clipping_ratio,
                    "silence_ratio": round(silence_w / max(num_w, 1), 3),
                    "discontinuities": discont,
                    "events_detected": len(existing_events),
                    "spectrogram_path": str(spec_p),
                    "waveform_path": str(wave_p),
                    "events": existing_events,
                }
        else:
            acoustic = {"source_id": source_id, "has_audio": False, "metadata": audio_meta, "events_detected": 0}

    prior_reports = [] if force_reexamine else audio_examination.list_reports(source_id=source_id, case_id=case_id)
    if prior_reports:
        df_audio = prior_reports[0]
    else:
        df_audio = audio_examination.examine_audio(source_id, case_id, use_vad=use_vad)

    raw_checks = df_audio.get("checks") or []
    if isinstance(raw_checks, list):
        checks_by_family = {
            str(c.get("family") or f"check_{idx}"): c
            for idx, c in enumerate(raw_checks)
            if isinstance(c, dict)
        }
    elif isinstance(raw_checks, dict):
        checks_by_family = dict(raw_checks)
    else:
        checks_by_family = {}

    flat_findings: List[Dict[str, Any]] = []
    for fam, c in checks_by_family.items():
        if isinstance(c, dict):
            for f in (c.get("findings") or []):
                if isinstance(f, dict):
                    flat_findings.append({"family": f.get("family") or fam, **f})
    if not flat_findings and isinstance(df_audio.get("findings"), list):
        flat_findings = list(df_audio["findings"])

    outcome = df_audio.get("assessment") or "INCONCLUSIVE"
    reasons = df_audio.get("assessment_reasons") or []
    reason_str = " ".join(str(r) for r in reasons) if isinstance(reasons, list) else str(df_audio.get("assessment_reason") or df_audio.get("reason") or "")
    report_ref = Path(str(df_audio.get("report_path") or "")).stem or None
    return {
        "modality": "Audio",
        "source_id": source_id,
        "file_name": Path(file_path).name,
        "sha256": expected_sha,
        "hash_status": df_audio.get("hash_status") or "MATCH",
        "exam_id": df_audio.get("exam_id") or report_ref,
        "assessment": outcome,
        "assessment_label": ASSESSMENT_LABELS.get(outcome, outcome),
        "reason": reason_str,
        "findings_count": int(len([f for f in flat_findings if str(f.get("strength", "")).lower() in ("moderate", "strong")])),
        "suspicious_intervals": df_audio.get("suspicious_intervals", []),
        "checks": checks_by_family,
        "findings": flat_findings,
        "metadata": df_audio.get("container") or df_audio.get("metadata") or acoustic.get("metadata", {}),
        "not_available": df_audio.get("not_examined") or df_audio.get("not_available") or [],
        "limitations": df_audio.get("limitations", []),
        "acoustic": acoustic,
        "waveform_path": acoustic.get("waveform_path") or "",
        "spectrogram_path": acoustic.get("spectrogram_path") or "",
    }


def _run_image_exam_for_source(
    src: Dict[str, Any],
    case_id: str,
    force_reexamine: bool = False,
) -> Dict[str, Any]:
    from services.forensics.image_forensics import run_image_forensic_audit

    source_id = src["source_id"]
    file_path = str(src["file_path"])
    expected_sha = src.get("sha256_hash") or compute_sha256(file_path)

    dec = authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id, strict_forensic_clearance=False)
    if not dec.allowed:
        return {
            "modality": "Photo",
            "source_id": source_id,
            "file_name": Path(file_path).name,
            "sha256": expected_sha,
            "hash_status": "MISMATCH" if "mismatch" in dec.reason.lower() else "UNKNOWN",
            "exam_id": None,
            "assessment": "INCONCLUSIVE",
            "assessment_label": ASSESSMENT_LABELS["INCONCLUSIVE"],
            "reason": dec.reason,
            "findings_count": 0,
            "file_format": Path(file_path).suffix.lstrip(".").upper(),
            "width": 0,
            "height": 0,
            "ela_mean": 0.0,
            "ela_p95": 0.0,
            "ela_max": 0.0,
            "noise_variance_std": 0.0,
            "ela_heatmap_path": "",
            "noise_map_path": "",
            "exif": {},
            "compression": {},
            "indicators": [],
        }

    reports = [] if force_reexamine else db_manager.get_image_forensic_reports(source_id=source_id)
    if reports:
        raw = reports[0]
        rep = {
            "report_id": raw.get("report_id"),
            "source_id": source_id,
            "sha256_hash": raw.get("sha256_hash"),
            "hash_match": raw.get("sha256_hash") == expected_sha,
            "file_format": raw.get("file_format"),
            "width": raw.get("width"),
            "height": raw.get("height"),
            "exif": json.loads(raw.get("exif_json") or "{}"),
            "compression": json.loads(raw.get("compression_json") or "{}"),
            "ela_mean": raw.get("ela_mean"),
            "ela_max": raw.get("ela_max"),
            "ela_p95": raw.get("ela_p95"),
            "noise_variance_std": raw.get("noise_variance_std"),
            "ela_heatmap_path": raw.get("ela_heatmap_path") or "",
            "noise_map_path": raw.get("noise_map_path") or "",
            "indicators": json.loads(raw.get("indicators_json") or "[]"),
            "summary": raw.get("summary") or "",
        }
    else:
        _advance_lifecycle_safely(source_id, case_id, expected_sha, "EXAMINING", "Demo Lab image forensic screening")
        rep = run_image_forensic_audit(file_path, source_id, expected_sha256=expected_sha, investigation_id=case_id)
        has_mod = any(str(i.get("severity", "")).upper() in ("MODERATE", "HIGH") for i in rep.get("indicators", []))
        _advance_lifecycle_safely(
            source_id, case_id, rep.get("sha256_hash") or expected_sha,
            "REVIEW_REQUIRED" if has_mod else "CLEARED_FOR_PROCESSING",
            rep.get("summary") or "Image forensic audit completed",
        )

    indicators = rep.get("indicators") or []
    high_or_mod = [i for i in indicators if str(i.get("severity", "")).upper() in ("MODERATE", "HIGH")]
    assessment = "POTENTIAL_TAMPERING" if high_or_mod else "NO_ANOMALY"
    return {
        "modality": "Photo",
        "source_id": source_id,
        "file_name": Path(file_path).name,
        "sha256": expected_sha,
        "hash_status": "MATCH" if rep.get("hash_match", False) else "MISMATCH",
        "exam_id": rep.get("report_id"),
        "assessment": assessment,
        "assessment_label": "Indicator(s) flagged for review" if high_or_mod else "No moderate screening indicator",
        "reason": rep.get("summary") or "",
        "findings_count": len(high_or_mod),
        "file_format": rep.get("file_format"),
        "width": rep.get("width"),
        "height": rep.get("height"),
        "ela_mean": rep.get("ela_mean"),
        "ela_p95": rep.get("ela_p95"),
        "ela_max": rep.get("ela_max"),
        "noise_variance_std": rep.get("noise_variance_std"),
        "ela_heatmap_path": rep.get("ela_heatmap_path") or "",
        "noise_map_path": rep.get("noise_map_path") or "",
        "exif": rep.get("exif") or {},
        "compression": rep.get("compression") or {},
        "indicators": indicators,
    }


# ---------------------------------------------------------------------------
# Comparison & Indicator Evaluation
# ---------------------------------------------------------------------------

def _extract_observed_tags(result: Dict[str, Any], modality: str) -> List[str]:
    tags: List[str] = []
    if result.get("assessment"):
        tags.append(str(result["assessment"]))
    if modality in ("CCTV", "MULTIMODAL"):
        for t in result.get("tests", []):
            if str(t.get("status", "")).upper() in ("COMPLETED", "WARNING") and any(
                str(f.get("test_key")) == t.get("test_key") and str(f.get("strength", "")).lower() in ("moderate", "strong", "weak")
                for f in result.get("findings", [])
            ):
                tags.append(str(t.get("test_key")))
        for f in result.get("findings", []):
            if str(f.get("strength", "")).lower() in ("moderate", "strong"):
                tags.append(f"{f.get('test_key')}:{f.get('kind')}")
                tags.append(str(f.get("kind")))
        mm_aud = result.get("multimodal_audio") or {}
        for f in mm_aud.get("findings", []):
            if str(f.get("strength", "")).lower() in ("moderate", "strong"):
                tags.append(f"{f.get('family')}:{f.get('kind')}")
                tags.append(str(f.get("kind")))
    elif modality == "Audio":
        for f in result.get("findings", []):
            if str(f.get("strength", "")).lower() in ("moderate", "strong", "weak"):
                tags.append(f"{f.get('family')}:{f.get('kind')}")
                tags.append(str(f.get("kind")))
    elif modality == "Photo":
        for ind in result.get("indicators", []):
            tags.append(str(ind.get("kind") or ind.get("indicator") or ""))
        if float(result.get("ela_mean") or 0) > 0:
            tags.append("ELA_COMPUTED")
    return tags


def _build_delta_summary(
    spec: DemoCaseSpec,
    orig: Dict[str, Any],
    alt: Dict[str, Any],
) -> Dict[str, Any]:
    rows: List[Dict[str, str]] = [
        {
            "Dimension": "SHA-256 Digest (byte identity only)",
            "Original": str(orig.get("sha256") or "")[:24] + "...",
            "Altered": str(alt.get("sha256") or "")[:24] + "...",
            "Delta / Interpretation": (
                "Changed (expected byte difference; not proof of tampering)"
                if orig.get("sha256") != alt.get("sha256")
                else "Identical bytes"
            ),
        },
        {
            "Dimension": "Overall Screening Assessment",
            "Original": f"{orig.get('assessment')} ({orig.get('assessment_label')})",
            "Altered": f"{alt.get('assessment')} ({alt.get('assessment_label')})",
            "Delta / Interpretation": (
                "Shifted toward concern/indicator"
                if orig.get("assessment") != alt.get("assessment")
                else f"Same outcome ({alt.get('assessment')})"
            ),
        },
        {
            "Dimension": "Significant Indicators / Findings",
            "Original": str(orig.get("findings_count", 0)),
            "Altered": str(alt.get("findings_count", 0)),
            "Delta / Interpretation": f"{int(alt.get('findings_count', 0)) - int(orig.get('findings_count', 0)):+d}",
        },
    ]

    extra: Dict[str, Any] = {}
    if spec.intake_modality == "CCTV":
        o_meta, a_meta = orig.get("metadata") or {}, alt.get("metadata") or {}
        rows.append({
            "Dimension": "Duration / FPS / Codec",
            "Original": f"{o_meta.get('duration_s', '-')}s @ {o_meta.get('average_frame_rate', '-')} fps ({o_meta.get('video_codec', '-')})",
            "Altered": f"{a_meta.get('duration_s', '-')}s @ {a_meta.get('average_frame_rate', '-')} fps ({a_meta.get('video_codec', '-')})",
            "Delta / Interpretation": f"Encoder orig='{o_meta.get('encoder_tag') or 'none'}' vs alt='{a_meta.get('encoder_tag') or 'none'}'",
        })
        if o_meta.get("reported_creation_time") != a_meta.get("reported_creation_time"):
            rows.append({
                "Dimension": "Reported creation_time (INFO)",
                "Original": str(o_meta.get("reported_creation_time") or "none"),
                "Altered": str(a_meta.get("reported_creation_time") or "none"),
                "Delta / Interpretation": "Self-reported container tag changed",
            })
        o_by = {t["test_key"]: t for t in orig.get("tests", [])}
        a_by = {t["test_key"]: t for t in alt.get("tests", [])}
        test_cmp = []
        for tkey in list(o_by) or list(a_by):
            ot = o_by.get(tkey, {})
            at = a_by.get(tkey, {})
            test_cmp.append({
                "test_key": tkey,
                "title": TEST_TITLES.get(tkey, tkey),
                "original_status": ot.get("status", "-"),
                "original_summary": ot.get("summary", "-"),
                "altered_status": at.get("status", "-"),
                "altered_summary": at.get("summary", "-"),
            })
        extra["video_test_comparison"] = test_cmp

    if spec.modality == "Audio" or spec.modality == "MULTIMODAL":
        o_ac = (orig.get("multimodal_audio") or orig).get("acoustic") or {}
        a_ac = (alt.get("multimodal_audio") or alt).get("acoustic") or {}
        o_ex = orig.get("multimodal_audio") or orig
        a_ex = alt.get("multimodal_audio") or alt
        rows.extend([
            {
                "Dimension": "Audio Duration (s)",
                "Original": f"{o_ac.get('duration_sec', '-')}",
                "Altered": f"{a_ac.get('duration_sec', '-')}",
                "Delta / Interpretation": "Stream duration comparison",
            },
            {
                "Dimension": "Silence Ratio / Discontinuities",
                "Original": f"{o_ac.get('silence_ratio', '-')} / {o_ac.get('discontinuities', '-')}",
                "Altered": f"{a_ac.get('silence_ratio', '-')} / {a_ac.get('discontinuities', '-')}",
                "Delta / Interpretation": f"Clipping: {o_ac.get('clipping_ratio', 0):.4%} vs {a_ac.get('clipping_ratio', 0):.4%}",
            },
        ])
        chk_cmp = []
        o_ch = o_ex.get("checks") or {}
        a_ch = a_ex.get("checks") or {}
        if isinstance(o_ch, list):
            o_ch = {str(c.get("family") or i): c for i, c in enumerate(o_ch) if isinstance(c, dict)}
        if isinstance(a_ch, list):
            a_ch = {str(c.get("family") or i): c for i, c in enumerate(a_ch) if isinstance(c, dict)}
        for fam in list(o_ch) or list(a_ch):
            chk_cmp.append({
                "family": fam,
                "original_status": (o_ch.get(fam) or {}).get("status", "-"),
                "original_summary": (o_ch.get(fam) or {}).get("summary", "-"),
                "altered_status": (a_ch.get(fam) or {}).get("status", "-"),
                "altered_summary": (a_ch.get(fam) or {}).get("summary", "-"),
            })
        extra["audio_check_comparison"] = chk_cmp

    if spec.modality == "Photo":
        rows.extend([
            {
                "Dimension": "ELA Mean / P95 / Max",
                "Original": f"{orig.get('ela_mean', 0):.3f} / {orig.get('ela_p95', 0):.2f} / {orig.get('ela_max', 0):.2f}",
                "Altered": f"{alt.get('ela_mean', 0):.3f} / {alt.get('ela_p95', 0):.2f} / {alt.get('ela_max', 0):.2f}",
                "Delta / Interpretation": (
                    f"Δela_mean={float(alt.get('ela_mean', 0)) - float(orig.get('ela_mean', 0)):+.3f}, "
                    f"Δnoise_std={float(alt.get('noise_variance_std', 0)) - float(orig.get('noise_variance_std', 0)):+.3f}"
                ),
            },
            {
                "Dimension": "JPEG Quantization Lum Mean",
                "Original": str((orig.get("compression") or {}).get("luminance_q_mean", "-")),
                "Altered": str((alt.get("compression") or {}).get("luminance_q_mean", "-")),
                "Delta / Interpretation": "Higher Q-mean generally reflects lower JPEG save quality / recompression",
            },
        ])
        o_exif, a_exif = orig.get("exif") or {}, alt.get("exif") or {}
        all_keys = sorted(set(o_exif) | set(a_exif))
        exif_diff = []
        for k in all_keys:
            ov, av = o_exif.get(k), a_exif.get(k)
            if ov is None:
                status = "ADDED"
            elif av is None:
                status = "REMOVED"
            elif str(ov) != str(av):
                status = "MODIFIED"
            else:
                status = "UNCHANGED"
            exif_diff.append({"tag": k, "original": str(ov or "-"), "altered": str(av or "-"), "status": status})
        extra["exif_diff"] = exif_diff

    observed = set(_extract_observed_tags(alt, spec.modality))
    if spec.modality == "Photo":
        if orig.get("ela_mean") != alt.get("ela_mean") or orig.get("ela_max") != alt.get("ela_max"):
            observed.add("ELA_HEATMAP_DELTA")
        if any(d.get("status") in ("MODIFIED", "REMOVED", "ADDED") for d in extra.get("exif_diff", [])):
            observed.add("EXIF_FIELD_DIFF")

    indicator_eval: List[Dict[str, str]] = []
    for exp in spec.expected_indicators:
        hit = exp in observed or any(exp in tag or tag.endswith(exp) for tag in observed)
        if spec.manipulation_type == "reencoding":
            verdict = "DETECTED (No false alarm)" if alt.get("assessment") == "NO_ANOMALY" else "UNEXPECTED_ALERT"
        elif hit:
            verdict = "DETECTED"
        elif alt.get("assessment") == "INCONCLUSIVE":
            verdict = "INCONCLUSIVE"
        else:
            verdict = "MISSED / NOT TRIGGERED"
        indicator_eval.append({"expected_indicator": exp, "outcome": verdict})

    return {"rows": rows, "indicator_evaluation": indicator_eval, **extra}


# ---------------------------------------------------------------------------
# PDF generation & orchestration
# ---------------------------------------------------------------------------

def export_case_pdf(
    case_id_or_folder: str,
    comparison: Optional[Dict[str, Any]] = None,
    root_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Generate/copy ReportLab forensic PDF(s) into Results/ and outputs/reports/."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from services.forensics.report import exam_pdf
    from services.reports.report_generator import esc

    spec = get_case_spec(case_id_or_folder)
    cdir = case_dir_path(spec, root_override)
    results_dir = cdir / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)
    snap = comparison or load_comparison_snapshot(spec.case_id, root_override)
    if not snap:
        raise ValueError(f"No comparison snapshot exists for {spec.case_id}; run examination first.")

    generated_pdfs: List[str] = []
    for role in ("original", "altered"):
        ex_id = (snap.get(role) or {}).get("exam_id")
        if ex_id and forensic_store.get_examination(ex_id):
            src_pdf = Path(exam_pdf(ex_id))
            dst_pdf = results_dir / f"{role.title()}_{src_pdf.name}"
            shutil.copy2(src_pdf, dst_pdf)
            generated_pdfs.append(str(dst_pdf))

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("DH1", parent=ss["Heading1"], fontSize=15, leading=19, textColor=colors.HexColor("#0f172a"))
    H2 = ParagraphStyle("DH2", parent=ss["Heading2"], fontSize=11, leading=14, textColor=colors.HexColor("#1e3a8a"), spaceBefore=8)
    BODY = ParagraphStyle("DB", parent=ss["Normal"], fontSize=8.6, leading=11.5)
    CELL = ParagraphStyle("DC", parent=ss["Normal"], fontSize=7.5, leading=10)
    HEAD = ParagraphStyle("DHD", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")

    def _tbl(headers: List[str], rows: List[List[str]], widths: List[float]) -> Table:
        data = [[Paragraph(esc(h), HEAD) for h in headers]]
        data += [[Paragraph(esc(c), CELL) for c in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("PADDING", (0, 0), (-1, -1), 3.5),
        ]))
        return t

    comp_pdf = results_dir / f"Comparison_Report_{spec.case_id}.pdf"
    story: List[Any] = [
        Paragraph(f"TRACE-AI Digital Forensics Comparison Report: {esc(spec.title)}", H1),
        Paragraph(f"Case ID: {esc(spec.case_id)} | Category: {esc(spec.category_label)} | "
                  f"Operation: {esc(spec.manipulation_type)} | Generated: {esc(datetime.now().strftime('%Y-%m-%d %H:%M'))}", BODY),
        Spacer(1, 3 * mm),
        Paragraph("<b>Forensic Scope Notice:</b> Automated indicators below assist technical review only; "
                  "they never determine guilt, intent, or legal authenticity.", BODY),
        Spacer(1, 3 * mm),
        Paragraph("1. Original vs. Altered Comparison", H2),
    ]
    drows = [[r["Dimension"], r["Original"], r["Altered"], r["Delta / Interpretation"]] for r in (snap.get("delta") or {}).get("rows", [])]
    if drows:
        story.append(_tbl(["Dimension", "Original (Ref)", "Altered (Questioned)", "Delta / Note"], drows, [36 * mm, 46 * mm, 46 * mm, 52 * mm]))

    story.append(Paragraph("2. Expected Indicator Verification", H2))
    ind_rows = [[r["expected_indicator"], r["outcome"]] for r in (snap.get("delta") or {}).get("indicator_evaluation", [])]
    if ind_rows:
        story.append(_tbl(["Expected Indicator / Check", "Observed System Outcome"], ind_rows, [110 * mm, 70 * mm]))

    for label_role in ("original", "altered"):
        sub = snap.get(label_role) or {}
        for img_key, cap in (("ela_heatmap_path", "ELA Heatmap"), ("noise_map_path", "Noise Variance Map"), ("spectrogram_path", "Mel-Spectrogram")):
            ip = sub.get(img_key)
            if ip and Path(str(ip)).is_file():
                story.append(Spacer(1, 2 * mm))
                story.append(Paragraph(f"{esc(label_role.title())} — {esc(cap)}", BODY))
                story.append(RLImage(str(ip), width=165 * mm, height=45 * mm, kind="proportional"))
    ref_diff = (snap.get("delta") or {}).get("audio_reference_diff") or {}
    diff_png = ref_diff.get("diff_spectrogram_path")
    if diff_png and Path(str(diff_png)).is_file():
        story.append(Spacer(1, 2 * mm))
        story.append(Paragraph("Differential Waveform & Mel-Spectrogram (|Altered - Original|)", BODY))
        story.append(RLImage(str(diff_png), width=165 * mm, height=52 * mm, kind="proportional"))

    story.append(Paragraph("3. Inherent Limitations & Non-Claims", H2))
    for lim in FORENSIC_PRINCIPLES:
        story.append(Paragraph(f"- {esc(lim)}", BODY))

    doc = SimpleDocTemplate(str(comp_pdf), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    doc.build(story)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    master_copy = cfg.REPORTS_DIR / comp_pdf.name
    shutil.copy2(comp_pdf, master_copy)
    generated_pdfs.insert(0, str(comp_pdf))
    return {"comparison_pdf": str(comp_pdf), "reports_dir_pdf": str(master_copy), "pdfs": generated_pdfs}


def run_case_comparison(
    case_id_or_folder: str,
    root_override: Optional[str | Path] = None,
    actor: str = "Demo Lab Operator",
    classify_audio: bool = True,
    use_vad: bool = True,
    export_pdf: bool = True,
    force_reexamine: bool = False,
    seal_custody: bool = False,
) -> Dict[str, Any]:
    """Import evidence idempotently, execute real TRACE-AI engines on Original & Altered, and persist comparisons."""
    spec = get_case_spec(case_id_or_folder)
    ensure_demo_lab_structure(root_override)
    imp = import_case_evidence(spec.case_id, root_override=root_override, actor=actor)
    orig_src = imp["original"]["source"]
    alt_src = imp["altered"]["source"]

    if spec.modality == "CCTV":
        orig_res = _run_video_exam_for_source(orig_src, spec.case_id, actor, classify_audio=classify_audio, force_reexamine=force_reexamine)
        alt_res = _run_video_exam_for_source(alt_src, spec.case_id, actor, classify_audio=classify_audio, force_reexamine=force_reexamine)
    elif spec.modality == "MULTIMODAL":
        orig_res = _run_video_exam_for_source(orig_src, spec.case_id, actor, classify_audio=classify_audio, force_reexamine=force_reexamine)
        alt_res = _run_video_exam_for_source(alt_src, spec.case_id, actor, classify_audio=classify_audio, force_reexamine=force_reexamine)
        try:
            orig_res["multimodal_audio"] = _run_audio_exam_for_source(orig_src, spec.case_id, use_vad=use_vad, force_reexamine=force_reexamine)
            alt_res["multimodal_audio"] = _run_audio_exam_for_source(alt_src, spec.case_id, use_vad=use_vad, force_reexamine=force_reexamine)
        except Exception as exc:
            log.warning("Multimodal audio companion exam partial error on %s: %s", spec.case_id, exc)
    elif spec.modality == "Audio":
        orig_res = _run_audio_exam_for_source(orig_src, spec.case_id, use_vad=use_vad, force_reexamine=force_reexamine)
        alt_res = _run_audio_exam_for_source(alt_src, spec.case_id, use_vad=use_vad, force_reexamine=force_reexamine)
    elif spec.modality == "Photo":
        orig_res = _run_image_exam_for_source(orig_src, spec.case_id, force_reexamine=force_reexamine)
        alt_res = _run_image_exam_for_source(alt_src, spec.case_id, force_reexamine=force_reexamine)
    else:
        raise ValueError(f"Unsupported demo case modality: {spec.modality}")

    delta = _build_delta_summary(spec, orig_res, alt_res)
    if spec.modality in ("Audio", "MULTIMODAL"):
        try:
            from services.forensics import audio_examination
            diff_png = cfg.ACOUSTIC_DIR / f"{alt_src['source_id']}_diff_spectrogram.png"
            delta["audio_reference_diff"] = audio_examination.compare_audio_to_reference(
                orig_src["file_path"], alt_src["file_path"], out_diff_png=diff_png
            )
        except Exception as exc:
            log.warning("Audio reference differential failed on %s: %s", spec.case_id, exc)
    manifest = load_case_manifest(spec.case_id, root_override)

    record_custody_event(
        spec.case_id,
        alt_src["source_id"],
        f"{actor} (self-declared)",
        "DEMO_LAB_COMPARISON",
        sha256_before=orig_res.get("sha256") or "",
        sha256_after=alt_res.get("sha256") or "",
        details=f"Compared {orig_res.get('assessment')} vs {alt_res.get('assessment')} for {spec.folder_name}",
    )
    db_manager.log_investigator_action(
        "Demo Lab Forensic Comparison",
        "Investigation",
        spec.case_id,
        f"{spec.folder_name}: orig={orig_res.get('assessment')} alt={alt_res.get('assessment')}",
    )

    seal_info = None
    if seal_custody:
        from services.forensics import custody_seal
        seal_info = custody_seal.seal_case(spec.case_id, actor=actor)

    cdir = case_dir_path(spec, root_override)
    results_dir = cdir / "Results"
    _atomic_write_json(results_dir / "original_examination.json", orig_res)
    _atomic_write_json(results_dir / "altered_examination.json", alt_res)

    comparison = {
        "case_id": spec.case_id,
        "folder_name": spec.folder_name,
        "category_dir": spec.category_dir,
        "category_label": spec.category_label,
        "title": spec.title,
        "modality": spec.modality,
        "manipulation_type": spec.manipulation_type,
        "expected_indicators": list(spec.expected_indicators),
        "description": spec.description,
        "examined_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "warnings": imp.get("warnings", []),
        "manifest": manifest,
        "original": orig_res,
        "altered": alt_res,
        "delta": delta,
        "principles": FORENSIC_PRINCIPLES,
        "pdfs": [],
        "seal": seal_info,
    }
    _atomic_write_json(results_dir / "comparison_result.json", comparison)

    if export_pdf:
        pdf_res = export_case_pdf(spec.case_id, comparison=comparison, root_override=root_override)
        comparison["pdfs"] = pdf_res.get("pdfs", [])
        comparison["comparison_pdf"] = pdf_res.get("comparison_pdf")
        _atomic_write_json(results_dir / "comparison_result.json", comparison)

    return comparison


def get_case_custody_summary(case_id_or_folder: str) -> Dict[str, Any]:
    spec = get_case_spec(case_id_or_folder)
    from services.forensics import custody_seal
    events = custody_seal.custody_events(spec.case_id)
    seal = custody_seal.verify_case(spec.case_id)
    sources = db_manager.get_sources_for_case(spec.case_id, exclude_test=True)
    return {
        "case_id": spec.case_id,
        "sources": sources,
        "events": events,
        "seal": seal,
    }
