"""Test fixtures: isolated temporary 4-database and upload/output test environment.

Synthetic records exist only inside tests; the application never generates sample data.
IMPORTANT: Do NOT import storage.db_manager at module top level before paths are redirected.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TRACE_AI_SKIP_IMPORT_MKDIR", "1")
# Demo case / cameras / rules are test fixtures (not seeded for real installations) and the demo loaders are
# developer tools; the automated tests use both (owner decision 2026-12-01). test_demo_data_cleanup checks the
# behaviour with both flags unset.
os.environ.setdefault("TRACE_AI_SEED_DEMO_FIXTURES", "1")
os.environ.setdefault("TRACE_AI_DEV_TOOLS", "1")
from core import config as _config  # noqa: E402


_ENV_KEYS = (
    "TRACE_AI_UPLOAD_DIR",
    "TRACE_AI_OUTPUT_DIR",
    "TRACE_AI_DATABASE_DIR",
    "TRACE_AI_MASTER_DB",
    "TRACE_AI_EVENTS_DB",
    "TRACE_AI_CROSS_CAMERA_DB",
    "TRACE_AI_CROSS_MODAL_DB",
)


def _snapshot_sqlite(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        return
    sconn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30.0)
    dconn = sqlite3.connect(str(dst))
    try:
        sconn.backup(dconn)
    finally:
        dconn.close()
        sconn.close()


_LEGACY_ROOTS = (r"C:\CrimeInvestigationAI", "C:/CrimeInvestigationAI")


def _rebase_fixture_paths(db_path: Path, tmp_root: Path) -> None:
    r"""The legacy snapshot stores absolute paths from when the project lived at C:\CrimeInvestigationAI.
    Point them at COPIES under tmp_root/legacy_root (copied from the current repository), never at the real files, so a
    test that deletes "its" evidence file can only delete a temporary copy. Only the isolated database copy is changed;
    the fixture database itself is never written."""
    if not db_path.is_file():
        return
    base = tmp_root / "legacy_root"

    def _rebase(value):
        if not isinstance(value, str):
            return value
        for old in _LEGACY_ROOTS:
            if value.startswith(old):
                rel = value[len(old):].lstrip("\/")
                dst = base / rel
                src = ROOT / rel
                if src.is_file() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                return str(dst)
        return value

    conn = sqlite3.connect(str(db_path))
    try:
        conn.create_function("trace_rebase", 1, _rebase)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")') if (r[2] or "").upper() in ("", "TEXT")]
            for c in cols:
                conn.execute(f'UPDATE "{t}" SET "{c}" = trace_rebase("{c}") WHERE substr("{c}", 1, ?) IN (?, ?)',
                             (len(_LEGACY_ROOTS[0]), *_LEGACY_ROOTS))
        conn.commit()
    finally:
        conn.close()


def _apply_isolated_paths(tmp_root: Path, copy_real_dbs: bool = False) -> Dict[str, Any]:
    """Redirect all 4 SQLite DBs and upload/output dirs into tmp_root."""
    saved: Dict[str, Any] = {
        "tmp_root": tmp_root,
        "env": {k: os.environ.get(k) for k in _ENV_KEYS},
        "config": {},
        "modules": [],
    }

    upload_dir = tmp_root / "uploads"
    output_dir = tmp_root / "outputs"
    db_dir = tmp_root / "database"
    for d in (upload_dir, output_dir, db_dir):
        d.mkdir(parents=True, exist_ok=True)

    master_db = db_dir / "investigation_master.db"
    events_db = output_dir / "event_reconstruction.db"
    cross_cam_db = output_dir / "cross_camera_links.db"
    cross_modal_db = output_dir / "evidence_graph_relationships.db"

    if copy_real_dbs:
        # Legacy suites copy "live" data. Since the 2026-12-01 demo-data cleanup the live databases no longer hold the
        # demonstration case those suites were written for, so a pre-cleanup snapshot kept as a test fixture is used
        # (tests/fixtures/legacy_live_snapshot/README.md); without the fixture, the live databases are copied as before.
        snap = ROOT / "tests" / "fixtures" / "legacy_live_snapshot"
        use_snap = (snap / "investigation_master.db").is_file()
        _snapshot_sqlite(snap / "investigation_master.db" if use_snap else _config.MASTER_DB_PATH, master_db)
        _snapshot_sqlite(snap / "event_reconstruction.db" if use_snap else _config.EVENTS_DB_PATH, events_db)
        _snapshot_sqlite(snap / "cross_camera_links.db" if use_snap else _config.CROSS_CAMERA_DB_PATH, cross_cam_db)
        _snapshot_sqlite(snap / "evidence_graph_relationships.db" if use_snap else _config.CROSS_MODAL_DB_PATH,
                         cross_modal_db)
        if use_snap:
            for _copy in (master_db, events_db, cross_cam_db, cross_modal_db):
                _rebase_fixture_paths(_copy, tmp_root)

    os.environ["TRACE_AI_UPLOAD_DIR"] = str(upload_dir)
    os.environ["TRACE_AI_OUTPUT_DIR"] = str(output_dir)
    os.environ["TRACE_AI_DATABASE_DIR"] = str(db_dir)
    os.environ["TRACE_AI_MASTER_DB"] = str(master_db)
    os.environ["TRACE_AI_EVENTS_DB"] = str(events_db)
    os.environ["TRACE_AI_CROSS_CAMERA_DB"] = str(cross_cam_db)
    os.environ["TRACE_AI_CROSS_MODAL_DB"] = str(cross_modal_db)

    updates = {
        "UPLOAD_DIR": upload_dir,
        "OUTPUT_DIR": output_dir,
        "DATABASE_DIR": db_dir,
        "MASTER_DB_PATH": master_db,
        "EVENTS_DB_PATH": events_db,
        "CROSS_CAMERA_DB_PATH": cross_cam_db,
        "CROSS_MODAL_DB_PATH": cross_modal_db,
        "EVIDENCE_FRAMES_DIR": output_dir / "evidence_frames",
        "ANNOTATED_VIDEOS_DIR": output_dir / "annotated_videos",
        "PHOTO_EVIDENCE_DIR": output_dir / "photo_evidence",
        "AUDIO_EVIDENCE_DIR": output_dir / "audio_evidence",
        "REPORTS_DIR": output_dir / "reports",
        "GRAPHS_DIR": output_dir / "evidence_graphs",
        "AUTHENTICITY_DIR": output_dir / "authenticity_visualizations",
        "ACOUSTIC_DIR": output_dir / "acoustic_spectrograms",
        "ENHANCED_MEDIA_DIR": output_dir / "enhanced_media",
        "DOCUMENTS_DIR": output_dir / "document_artifacts",
        "HYPOTHESIS_DIR": output_dir / "hypothesis_reports",
        "COVERAGE_DIR": output_dir / "coverage_reports",
        "FIND_DIR": output_dir / "find_evidence",
        "FIND_CROPS_DIR": output_dir / "find_evidence" / "crops",
        "FIND_HOME_DIR": output_dir / "find_evidence" / "home",
        "FIND_SHOP_DIR": output_dir / "find_evidence" / "shop",
        "FIND_REF_IMAGES_DIR": output_dir / "find_evidence" / "reference_images",
        "PROTECT_DIR": output_dir / "protect_evidence",
        "PROTECT_SNAPSHOTS_DIR": output_dir / "protect_evidence" / "snapshots",
        "PROTECT_CLIPS_DIR": output_dir / "protect_evidence" / "clips",
        "PROTECT_AUDIO_DIR": output_dir / "protect_evidence" / "audio",
        "PROTECT_SIMULATION_UPLOADS_DIR": output_dir / "protect_evidence" / "sim_uploads",
        "LOG_DIR": output_dir / "logs",
    }
    for attr, val in updates.items():
        saved["config"][attr] = getattr(_config, attr)
        setattr(_config, attr, val)
        if attr.endswith("_DIR"):
            val.mkdir(parents=True, exist_ok=True)

    # Patch already-imported service modules & storage.db_manager
    from storage import db_manager

    for attr, val in (
        ("MASTER_DB_PATH", master_db),
        ("CROSS_CAMERA_DB_PATH", cross_cam_db),
    ):
        if hasattr(db_manager, attr):
            saved["modules"].append((db_manager, attr, getattr(db_manager, attr)))
            setattr(db_manager, attr, val)

    module_patches = [
        ("services.events.event_reconstruction", "DATABASE_PATH", events_db),
        ("services.correlation.cross_camera_linking", "DATABASE", cross_cam_db),
        ("services.correlation.cross_modal_correlation", "GRAPH_DB_PATH", cross_modal_db),
        ("services.correlation.cross_modal_correlation", "OUTPUT_DIR", output_dir),
        ("services.media.intake", "UPLOAD_DIR", upload_dir),
        ("services.media.cache_isolation", "OUTPUT_DIR", output_dir),
        ("services.media.media_processor", "OUTPUT_DIR", output_dir),
        ("services.media.media_processor", "EVIDENCE_FRAMES_DIR", updates["EVIDENCE_FRAMES_DIR"]),
        ("services.media.media_processor", "ANNOTATED_VIDEOS_DIR", updates["ANNOTATED_VIDEOS_DIR"]),
        ("services.media.media_processor", "AUDIO_EVIDENCE_DIR", updates["AUDIO_EVIDENCE_DIR"]),
        ("services.detection.yolo_detector", "OUTPUT_DIR", output_dir),
        ("services.detection.yolo_detector", "EVIDENCE_FRAMES_DIR", updates["EVIDENCE_FRAMES_DIR"]),
        ("services.detection.yolo_detector", "ANNOTATED_VIDEOS_DIR", updates["ANNOTATED_VIDEOS_DIR"]),
        ("services.detection.yolo_detector", "PHOTO_EVIDENCE_DIR", updates["PHOTO_EVIDENCE_DIR"]),
        ("services.audio.acoustic_forensics", "ACOUSTIC_DIR", updates["ACOUSTIC_DIR"]),
        ("services.audio.whisper_transcriber", "OUTPUT_DIR", output_dir),
        ("services.audio.whisper_transcriber", "AUDIO_EVIDENCE_DIR", updates["AUDIO_EVIDENCE_DIR"]),
        ("services.evidence_graph.visualization", "GRAPHS_DIR", updates["GRAPHS_DIR"]),
        ("services.find.finder_engine", "FIND_DIR", updates["FIND_DIR"]),
        ("services.find.finder_engine", "FIND_CROPS_DIR", updates["FIND_CROPS_DIR"]),
        ("services.find.finder_engine", "FIND_HOME_DIR", updates["FIND_HOME_DIR"]),
        ("services.find.finder_engine", "FIND_SHOP_DIR", updates["FIND_SHOP_DIR"]),
        ("services.find.finder_engine", "FIND_REF_IMAGES_DIR", updates["FIND_REF_IMAGES_DIR"]),
        ("services.forensics.authenticity", "AUTHENTICITY_DIR", updates["AUTHENTICITY_DIR"]),
        ("services.forensics.image_forensics", "AUTHENTICITY_DIR", updates["AUTHENTICITY_DIR"]),
        ("services.forensics.document_forensics", "DOCUMENTS_DIR", updates["DOCUMENTS_DIR"]),
        ("services.forensics.enhancement_studio", "ENHANCED_MEDIA_DIR", updates["ENHANCED_MEDIA_DIR"]),
        ("services.forensics.frame_examiner", "ENHANCED_DIR", updates["ENHANCED_MEDIA_DIR"]),
        ("services.forensics.examination", "FORENSICS_DIR", output_dir / "forensics"),
        ("services.forensics.report", "OUTPUT_DIR", output_dir),
        ("services.forensics.report", "REPORTS_DIR", updates["REPORTS_DIR"]),
        ("services.protect.protect_engine", "PROTECT_DIR", updates["PROTECT_DIR"]),
        ("services.protect.protect_engine", "PROTECT_SNAPSHOTS_DIR", updates["PROTECT_SNAPSHOTS_DIR"]),
        ("services.protect.protect_engine", "PROTECT_CLIPS_DIR", updates["PROTECT_CLIPS_DIR"]),
        ("services.protect.protect_engine", "PROTECT_SIMULATION_UPLOADS_DIR", updates["PROTECT_SIMULATION_UPLOADS_DIR"]),
        ("services.reconstruction.blender_scene_compiler", "OUTPUT_DIR", output_dir),
        ("services.reconstruction.blender_scene_compiler", "SCENES_DIR", output_dir / "blender_scenes"),
        ("services.reconstruction.voice_input", "AUDIO_EVIDENCE_DIR", updates["AUDIO_EVIDENCE_DIR"]),
        ("services.reports.report_generator", "OUTPUT_DIR", output_dir),
        ("services.reports.report_generator", "REPORTS_DIR", updates["REPORTS_DIR"]),
    ]
    (output_dir / "blender_scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "forensics").mkdir(parents=True, exist_ok=True)
    for mod_name, attr, val in module_patches:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr):
            saved["modules"].append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, val)
            if str(attr).endswith("_DIR"):
                Path(val).mkdir(parents=True, exist_ok=True)

    return saved


def _restore_isolated_paths(saved: Dict[str, Any]) -> None:
    if not saved:
        return
    for mod, attr, orig in reversed(saved.get("modules", [])):
        setattr(mod, attr, orig)
    for attr, orig in saved.get("config", {}).items():
        setattr(_config, attr, orig)
    for k, orig in saved.get("env", {}).items():
        if orig is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = orig
    shutil.rmtree(saved["tmp_root"], ignore_errors=True)


class TempDatabaseCase(unittest.TestCase):
    """Points all 4 DBs and upload/output dirs at a fresh temporary environment for each test."""

    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix="crime_ai_test_"))
        self._saved_env = _apply_isolated_paths(tmp, copy_real_dbs=False)
        from storage import db_manager

        db_manager.init_database()

    def tearDown(self):
        try:
            from services.forensics import examination as FX
            from services.find import finder_engine as FE

            FX.drain(timeout=600)
            FE.drain(timeout=600)
        except Exception as exc:
            raise RuntimeError(
                f"Refusing to restore database paths: worker drain failed ({type(exc).__name__}: {exc})"
            ) from exc
        _restore_isolated_paths(getattr(self, "_saved_env", {}))


def obs(oid, source_id, camera, t, obj="person", track="", modality="CCTV", conf=0.8, status="Pending",
        transcript="", end=None):
    return {
        "Observation ID": oid, "Modality": modality, "Source": f"{source_id}.mp4", "Source ID": source_id,
        "Camera ID": camera, "Timestamp": f"{t:.2f}", "Timestamp (seconds)": t, "Segment End (seconds)": end,
        "Object": obj, "Raw Track ID": track, "Track ID": track or ("Not applicable" if modality != "CCTV" else "Untracked"),
        "Confidence": conf, "Bounding Box": "", "Observation": f"{obj} at {t}", "Original Transcript": transcript,
        "English Translation": transcript, "Detected Language": "en" if transcript else "",
        "Language Probability": None, "Evidence Path": "", "Review Status": status, "Review Notes": "",
        "Reviewed At": "", "Created At": "",
    }


def source(sid, camera, modality="CCTV", start="", location=""):
    return {"source_id": sid, "source_name": f"{sid}.mp4", "camera_id": camera, "modality": modality,
            "recorded_start": start, "location": location, "file_path": "", "sha256_hash": sid * 4,
            "duration_seconds": 120.0, "upload_time": "2026-11-18 10:00:00"}


def frame(rows):
    return pd.DataFrame(rows)


_isolation: Dict[str, Any] = {}


def isolate_real_database() -> None:
    """Work on a consistent temporary copy of all 4 DBs + isolated upload/output dirs."""
    global _isolation
    tmp = Path(tempfile.mkdtemp(prefix="crime_ai_copy_"))
    _isolation = _apply_isolated_paths(tmp, copy_real_dbs=True)
    from storage import db_manager

    db_manager.init_database()


def restore_real_database() -> None:
    global _isolation
    from services.forensics import examination as FX
    from services.find import finder_engine as FE

    try:
        FX.drain(timeout=600)
        FE.drain(timeout=600)
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to restore real database paths: worker drain failed ({type(exc).__name__}: {exc})"
        ) from exc
    if _isolation:
        _restore_isolated_paths(_isolation)
        _isolation = {}
