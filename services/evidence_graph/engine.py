"""Heterogeneous temporal evidence graph.

The graph is *derived*: it is rebuilt from the stored case data (sources, AI
observations, events, stored proposals and investigator decisions) by explicit,
documented rules. Nothing is persisted here, so the graph can always be
re-derived and every edge can be explained.

Each edge carries:
    relation    one of schema.RELATIONS
    confidence  0..1 (rule-specific; documented in `reasoning`)
    reasoning   human-readable justification, including thresholds used
    origin      Evidence registry | Derived rule | AI proposal | Investigator
    status      review status for proposals/decisions; "System" for registry/rule facts
    provenance  list of source / observation / record IDs the edge was derived from
    basis       clock basis for temporal claims (shared-clock / anchored) or ""

Each node carries `type`, `label`, timing (`t_start`/`t_end` source-relative seconds,
`abs_start`/`abs_end` ISO strings when the source clock is anchored) and provenance.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
import pandas as pd

from core.config import (
    HEARD_DURING_WINDOW_S,
    SIMULTANEITY_CONTRADICTION_S,
    TEMPORAL_OVERLAP_SLACK_S,
    get_logger,
)
from core.timebase import Timebase
from services.evidence_graph import appearance
from services.evidence_graph import schema as S

log = get_logger("evidence_graph")

EVENT_CHRONOLOGY_MAX_GAP_S = 300.0
IDENTITY_RELATIONS = {"POSSIBLY_SAME_OBJECT", "CROSSED_CAMERA"}

# Stored cross-modal proposal type -> graph relation
CROSS_MODAL_MAP = {
    "CCTV_AUDIO_MENTION": "SUPPORTS",
    "AUDIO_PHOTO_MENTION": "SUPPORTS",
    "CCTV_PHOTO_CONTEXT": "POSSIBLY_SAME_OBJECT",
}


def _investigator_relation(rel_type: str) -> Optional[str]:
    t = (rel_type or "").upper()
    if t.startswith("TRANSIT_PATH"):
        return "CROSSED_CAMERA"
    if t.startswith("SAME_ENTITY"):
        return "POSSIBLY_SAME_OBJECT"
    if t.startswith("CO_OCCURRENCE"):
        return "TEMPORALLY_OVERLAPS"
    if t.startswith("SUSPICIOUS_PROXIMITY"):
        return "SPATIALLY_PROXIMATE"
    if t.startswith("DISTINCT_ENTITIES"):
        return "DISTINCT_ENTITIES"
    if t in S.RELATIONS:
        return t
    return "UNRESOLVED_RELATIONSHIP" if t else None


# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------
@dataclass
class CaseData:
    sources: List[Dict[str, Any]]
    observations: pd.DataFrame
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    event_members: pd.DataFrame = field(default_factory=pd.DataFrame)
    cross_camera_links: pd.DataFrame = field(default_factory=pd.DataFrame)
    cross_modal: pd.DataFrame = field(default_factory=pd.DataFrame)
    investigator_links: pd.DataFrame = field(default_factory=pd.DataFrame)
    track_associations: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Durable 3D reconstruction references of the case (reconstruction_registry); derived, never evidence.
    reconstructions: List[Dict[str, Any]] = field(default_factory=list)
    # Records ABOUT the case's files (never evidence of the incident; structural nodes only):
    # latest forensic examination per recording, PROTECT alerts imported into the case, FIND search imports.
    examinations: List[Dict[str, Any]] = field(default_factory=list)
    protect_alerts: List[Dict[str, Any]] = field(default_factory=list)
    find_searches: List[Dict[str, Any]] = field(default_factory=list)
    # Anonymous communication inputs (derived files of the case's own recordings; see _case_speakers):
    # speaker turn files, the latest call-analysis report per recording (entity findings), same-case speaker
    # similarity pairs at or above the review flag, and speaker / report files rejected while scoping.
    speakers: List[Dict[str, Any]] = field(default_factory=list)
    call_reports: List[Dict[str, Any]] = field(default_factory=list)
    speaker_similarity: List[Dict[str, Any]] = field(default_factory=list)
    comms_rejected: List[Dict[str, Any]] = field(default_factory=list)

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        h.update(repr(sorted((s["source_id"], s.get("camera_id"), s.get("location"), s.get("recorded_start"))
                             for s in self.sources)).encode())
        for df in (self.observations, self.events, self.event_members, self.cross_camera_links,
                   self.cross_modal, self.investigator_links, self.track_associations):
            if df is not None and not df.empty:
                h.update(str(int(pd.util.hash_pandas_object(df.astype(str), index=False).sum())).encode())
            h.update(b"|")
        h.update(repr(sorted((r.get("stable_id"), r.get("latest_version"), r.get("latest_content_id"))
                             for r in self.reconstructions)).encode())
        for rows, keys in ((self.examinations, _EXAM_FP_KEYS), (self.protect_alerts, _ALERT_FP_KEYS),
                           (self.find_searches, _FIND_FP_KEYS)):
            h.update(b"|")
            h.update(repr(sorted(tuple(str(r.get(k)) for k in keys) for r in rows)).encode())
        for rows, keys in ((self.speakers, _SPEAKER_FP_KEYS), (self.call_reports, _REPORT_FP_KEYS),
                           (self.speaker_similarity, _SIMILARITY_FP_KEYS), (self.comms_rejected, _REJECTED_FP_KEYS)):
            h.update(b"|")
            h.update(repr(sorted(tuple(str(r.get(k)) for k in keys) for r in rows)).encode())
        return h.hexdigest()[:16]


_EXAM_FP_KEYS = ("exam_id", "source_id", "status", "assessment", "hash_status", "sha256_verified", "review_status",
                 "finished_at", "link_basis")
_ALERT_FP_KEYS = ("alert_id", "status", "title", "rule_id", "priority", "is_simulation", "linked_sources")
_FIND_FP_KEYS = ("search_id", "source_id", "custody_events", "query", "sightings_recorded")
_SEARCH_REF = re.compile(r"\b(SRCH-[A-Z]+-[0-9A-Z-]+)")
# ``digest`` is the SHA-1 of the file bytes, so any change to a speaker file or report changes the cache key.
_SPEAKER_FP_KEYS = ("source_id", "file", "digest")
_REPORT_FP_KEYS = ("source_id", "file", "digest")
_SIMILARITY_FP_KEYS = ("source_a", "speaker_a", "source_b", "speaker_b", "cosine_similarity", "threshold")
_REJECTED_FP_KEYS = ("source_id", "input", "file", "reason")
_CHANNEL_PREFIX = re.compile(r"^\[Channel (\d+)\]")
# Kinds that transcript_mentions also produces: a call-report finding of one of these kinds reuses the existing
# ``mention:<kind>:<value>`` node instead of creating a second node for the same heard word.
_PATTERN_KINDS = {"date", "time", "money amount", "phone number", "reference code", "registration-like code",
                  "vocabulary term"}
SPEAKER_NOTE = "Anonymous turn group in ONE recording (baseline method or recording channel); not a person."
ENTITY_NOTE = "A word in model-made text, not an identification."


def _clean(row: Dict[str, Any]) -> Dict[str, Any]:
    """SQLite / pandas row -> plain dict with NaN and None as ''."""
    return {k: _txt(v) if not isinstance(v, (int, float)) or pd.isna(v) else v for k, v in row.items()}


def _protect_import_ids(alert_id: str) -> Dict[str, str]:
    """Record IDs that ``protect_engine.import_protect_alert_to_investigate`` gives an imported alert.

    Mirrors ``protect_engine._import_ids`` (kept here so the graph does not import the PROTECT engine and its video
    stack); ``tests/test_grf_more_inputs.py`` checks both agree.
    """
    h = hashlib.sha256(str(alert_id).encode("utf-8")).hexdigest()[:16].upper()
    return {"snapshot": f"PRT-SNAP-{h}", "clip": f"PRT-CLIP-{h}", "observation": f"PRT-OBS-{h}"}


def _case_examinations(case_id: str, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Latest forensic examination of each recording of the case (read only).

    The examinations table has no case column: ownership follows ``ui/case_scope._examination_owner`` - the
    examination's source reference if it names a registered source, else its file path when exactly one
    investigation registered that path. Examinations owned by another case are never returned.
    """
    from storage import db_manager, forensic_store

    own = {str(s["source_id"]): s for s in sources if s.get("source_id")}
    if not own:
        return []
    owner_by_id: Dict[str, str] = {}
    owners_by_path: Dict[str, set] = defaultdict(set)
    for s in db_manager.get_all_sources():
        owner_by_id[str(s["source_id"])] = str(s.get("investigation_id") or "")
        if s.get("file_path"):
            owners_by_path[str(s["file_path"])].add(str(s.get("investigation_id") or ""))
    own_by_path: Dict[str, List[str]] = defaultdict(list)
    for sid, s in own.items():
        if s.get("file_path"):
            own_by_path[str(s["file_path"])].append(sid)

    shared_paths = db_manager.link_shared_paths()   # files shared only through recorded cross-case links
    frame = forensic_store.list_examinations(limit=1_000_000)    # newest first
    latest: Dict[str, Dict[str, Any]] = {}
    for row in ([] if frame is None or frame.empty else frame.to_dict("records")):
        row = _clean(row)
        ref, path = str(row.get("context_ref") or ""), str(row.get("file_path") or "")
        if ref in owner_by_id:
            if owner_by_id[ref] != case_id:
                continue
            targets, basis = ([ref] if ref in own else []), "source reference"
        else:
            if owners_by_path.get(path, set()) != {case_id} and case_id not in shared_paths.get(path, set()):
                continue
            targets, basis = own_by_path.get(path, []), "file path"
        for sid in targets:
            if sid not in latest:
                latest[sid] = {**{k: row.get(k, "") for k in (
                    "exam_id", "context", "context_ref", "status", "assessment", "assessment_reason", "hash_status",
                    "sha256_at_intake", "sha256_verified", "review_status", "created_at", "finished_at",
                    "engine_version", "findings_count", "is_simulation")}, "source_id": sid, "link_basis": basis}
    return [latest[sid] for sid in sorted(latest)]


def _case_protect_alerts(case_id: str, sources: List[Dict[str, Any]],
                         source_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """PROTECT alerts whose ``investigation_id`` is this case (read only), with the recordings they became."""
    from storage import db_manager

    own = {str(s["source_id"]) for s in sources if s.get("source_id")}
    with db_manager.get_db_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM protect_alerts WHERE investigation_id = ? ORDER BY created_at, alert_id", (case_id,))]
    out = []
    for row in rows:
        row = _clean(row)
        aid = str(row.get("alert_id") or "")
        if not aid:
            continue
        ids = _protect_import_ids(aid)
        if source_id and str(source_id) not in (ids["snapshot"], ids["clip"]):
            continue                      # single-recording graph: only the alert imported as that recording
        linked = [sid for sid in (ids["snapshot"], ids["clip"]) if sid in own]
        # Nothing of the import is in the case (e.g. the record was removed): link the snapshot ID anyway so the
        # missing recording is reported as a broken reference instead of silently dropping the alert's link.
        title, cam, rule = str(row.get("title") or ""), str(row.get("camera_id") or ""), str(row.get("rule_id") or "")
        out.append({**{k: row.get(k, "") for k in (
            "alert_id", "event_id", "camera_id", "rule_id", "priority", "title", "description", "timestamp_str",
            "status", "category", "incident_id", "created_at")},
            "is_simulation": "yes" if (title.upper().startswith("[SIMULATION]") or "SIM" in cam.upper()
                                       or "SIM" in rule.upper()) else "no",
            "linked_sources": linked or [ids["snapshot"]]})
    return out


def _case_find_searches(case_id: str, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """FIND searches imported into the case, from its own IMPORTED_FROM_FIND custody events (read only)."""
    from storage import db_manager

    own = {str(s["source_id"]) for s in sources if s.get("source_id")}
    if not own:
        return []
    with db_manager.get_db_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT event_id, source_id, details, timestamp FROM chain_of_custody_events "
            "WHERE case_id = ? AND action = 'IMPORTED_FROM_FIND' ORDER BY timestamp, event_id", (case_id,))]
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("source_id") or "")
        m = _SEARCH_REF.search(str(row.get("details") or ""))
        if sid not in own or not m:
            continue
        rec = found.setdefault((m.group(1), sid), {"search_id": m.group(1), "source_id": sid, "custody_events": [],
                                                   "first_imported": str(row.get("timestamp") or "")})
        rec["custody_events"].append(str(row.get("event_id") or ""))
    if found:
        try:   # descriptive fields only; the custody event alone justifies the node
            ids = sorted({k[0] for k in found})
            with db_manager.get_db_connection() as conn:
                meta = {str(r["search_id"]): dict(r) for r in conn.execute(
                    f"SELECT * FROM find_searches WHERE search_id IN ({', '.join('?' * len(ids))})", ids)}
        except Exception:
            meta = {}
        for (srch, _), rec in found.items():
            m = _clean(meta.get(srch, {}))
            rec.update(query=str(m.get("target_object_query") or ""), environment=str(m.get("environment") or ""),
                       sightings_recorded=m.get("total_appearances", ""))
    return [found[k] for k in sorted(found)]


def _norm_value(value: str) -> str:
    """Normalised entity value for durable node IDs (as ``conversation_intel`` groups repeated entities)."""
    return re.sub(r"[\s-]+", " ", str(value or "").strip().lower())


def _file_digest(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _case_speakers(case_id: str, sources: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Anonymous speaker turn files (``<outputs>/audio_speakers/<source_id>.json``) of the case's own recordings.

    A file is used only when it names this recording, names this case or no case, and was made from the registered
    file (its SHA-256 equals the registered hash when both exist). Anything else is returned as rejected, with the
    reason, so the graph reports it instead of dropping it silently. Mean embeddings are not kept (similarity comes
    from ``speaker_segments.compare_speakers``).
    """
    from services.audio import speaker_segments as SS

    accepted, rejected = [], []
    for src in sources:
        sid = str(src.get("source_id") or "")
        if not sid:
            continue
        path = SS.speakers_path(sid)
        if not path.is_file():
            continue
        rec = SS.read_speaker_segments(sid)
        base = {"source_id": sid, "input": "speaker turns", "file": path.name, "relation": "SPOKEN_IN"}
        if not isinstance(rec, dict):
            rejected.append({**base, "reason": "speaker file could not be read"})
            continue
        registered, made_from = str(src.get("sha256_hash") or "").lower(), str(rec.get("sha256") or "").lower()
        reason = ("speaker file names another recording" if str(rec.get("source_id") or "") != sid else
                  "speaker file was made for another case" if rec.get("case_id") not in (None, "", case_id) else
                  "speaker file was made from a different file (SHA-256 differs from the registered hash)"
                  if registered and made_from and registered != made_from else "")
        if reason:
            rejected.append({**base, "reason": reason})
            continue
        accepted.append({
            "source_id": sid, "file": path.name, "digest": _file_digest(path), "mode": str(rec.get("mode") or ""),
            "method": str(rec.get("method") or ""), "version": str(rec.get("version") or ""),
            "sha256": made_from, "created_at": str(rec.get("created_at") or ""),
            "segments": [{"start": _num(g.get("start")), "end": _num(g.get("end")), "speaker": str(g.get("speaker")),
                          "channel": g.get("channel")} for g in rec.get("segments") or [] if g.get("speaker")],
            "speakers": [{k: sp.get(k) for k in ("label", "channel", "total_s", "segments", "windows")}
                         for sp in rec.get("speakers") or [] if sp.get("label")],
        })
    return accepted, rejected


def _case_call_reports(case_id: str, sources: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Latest call-analysis report of each recording of the case (``<outputs>/call_analysis/``), entity findings only.

    ``call_analysis.list_reports`` keeps only reports whose ``case_id`` is this case; a report that names another
    recording is rejected. Entities are the rule/lexicon findings of ``conversation_intel`` for that recording, each
    with its transcript observation ID, time and excerpt.
    """
    from services.audio import call_analysis as CA

    out, rejected = [], []
    for src in sources:
        sid = str(src.get("source_id") or "")
        if not sid:
            continue
        paths = CA.list_reports(sid, case_id=case_id)
        if not paths:
            continue
        rep = CA.read_report(paths[0])
        if not isinstance(rep, dict):
            continue
        if str(rep.get("source_id") or "") != sid:
            rejected.append({"source_id": sid, "input": "call analysis report", "file": paths[0].name,
                             "relation": "MENTIONS", "reason": "report names another recording"})
            continue
        intel = rep.get("intel") or {}
        out.append({
            "source_id": sid, "file": paths[0].name, "digest": _file_digest(paths[0]),
            "created_at": str(rep.get("created_at") or ""), "version": str(rep.get("version") or ""),
            "intel_version": str(intel.get("version") or ""),
            "entities": [{k: e.get(k) for k in ("finding_id", "kind", "value", "method", "observation_id", "start",
                                                "end", "timestamp", "excerpt")}
                         for e in intel.get("entities") or []
                         if e.get("kind") and e.get("value") and str(e.get("source_id") or sid) == sid],
        })
    return out, rejected


def _case_speaker_similarity(case_id: str, speakers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same-case speaker pairs of DIFFERENT recordings at or above ``speaker_segments.HIGH_SIMILARITY_FLAG``.

    Measured by ``speaker_segments.compare_speakers`` (cosine of MFCC-statistics embeddings, within one case only).
    Only pairs whose two recordings have an accepted speaker file in this graph are kept. The flag is the audio
    module's sorting aid: not calibrated and not a decision threshold.
    """
    from services.audio import speaker_segments as SS

    usable = {r["source_id"] for r in speakers}
    if len(usable) < 2:
        return []
    res = SS.compare_speakers(case_id)
    threshold = float(res.get("flag_threshold") or SS.HIGH_SIMILARITY_FLAG)
    out = []
    for p in res.get("pairs") or []:
        a, b = str(p.get("source_a") or ""), str(p.get("source_b") or "")
        v = _num(p.get("cosine_similarity"))
        if a == b or a not in usable or b not in usable or v is None:
            continue
        if not p.get("flag") and v < threshold:
            continue
        out.append({"source_a": a, "speaker_a": str(p.get("speaker_a")), "source_b": b,
                    "speaker_b": str(p.get("speaker_b")), "cosine_similarity": round(v, 4), "threshold": threshold,
                    "flag": str(p.get("flag") or ""), "kind": str(p.get("kind") or ""),
                    "note": str(res.get("note") or "")})
    return out


def load_case_data(
    source_id: Optional[str] = None,
    investigation_id: Optional[str] = None,
    allow_global: bool = False,
) -> CaseData:
    """Read everything the graph needs from the case databases.

    If source_id is specified, strictly isolate data to that single selected video:
    ONE SELECTED VIDEO = ONE INDEPENDENT EVIDENCE GRAPH.
    If investigation_id is specified, strictly isolate data to that case across all 4 DBs.
    If neither source_id nor investigation_id is specified and allow_global is False,
    return empty CaseData rather than leaking records across investigations.
    """
    if not source_id and not investigation_id and not allow_global:
        return CaseData(sources=[], observations=pd.DataFrame())

    from services.correlation import cross_camera_linking, cross_modal_correlation
    from services.correlation.track_association import get_associations as _associations
    from services.events import event_reconstruction
    from storage import db_manager

    def _safe(fn, *args, **kwargs) -> pd.DataFrame:
        try:
            out = fn(*args, **kwargs)
            return out if isinstance(out, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:  # a missing auxiliary DB must not break the graph
            log.warning("graph input %s unavailable: %s", getattr(fn, "__name__", fn), exc)
            return pd.DataFrame()

    cross_modal_correlation.initialise_correlation_database()
    if investigation_id:
        sources = db_manager.get_sources_for_case(investigation_id, exclude_test=True)
        observations = db_manager.get_all_observations_df(investigation_id=investigation_id)
    else:
        sources = db_manager.get_all_sources()
        observations = db_manager.get_all_observations_df()

    if source_id:
        sources = [s for s in sources if s.get("source_id") == source_id]
        if not observations.empty and "Source ID" in observations.columns:
            observations = observations[observations["Source ID"] == source_id].copy()

    valid_sids = {str(s["source_id"]) for s in sources if s.get("source_id")}
    valid_oids = (
        set(observations["Observation ID"].astype(str))
        if not observations.empty and "Observation ID" in observations.columns
        else set()
    )

    events = _safe(
        event_reconstruction.get_reconstructed_events,
        active_only=True,
        authorized_source_ids=sorted(valid_sids) if (investigation_id or source_id) else None,
        investigation_id=investigation_id,
        allow_global=allow_global and not investigation_id and not source_id,
    )
    if not events.empty and "source_id" in events.columns:
        events = events[events["source_id"].astype(str).isin(valid_sids)].copy()
    valid_eids = (
        set(events["event_id"].astype(str))
        if not events.empty and "event_id" in events.columns
        else set()
    )

    event_members = _safe(
        event_reconstruction.get_all_event_memberships,
        active_only=True,
        authorized_source_ids=sorted(valid_sids) if (investigation_id or source_id) else None,
        investigation_id=investigation_id,
        allow_global=allow_global and not investigation_id and not source_id,
    )
    if not event_members.empty:
        mask = pd.Series(True, index=event_members.index)
        if "event_id" in event_members.columns:
            mask &= event_members["event_id"].astype(str).isin(valid_eids)
        if "observation_id" in event_members.columns:
            mask &= event_members["observation_id"].astype(str).isin(valid_oids)
        event_members = event_members[mask].copy()

    if source_id:
        # In isolated single-video graph mode, cross-camera links between unrelated videos are suppressed
        cross_camera_links = pd.DataFrame()
        track_associations = pd.DataFrame()
    else:
        if investigation_id:
            cross_camera_links = (
                _safe(
                    cross_camera_linking.get_links,
                    active_events_only=True,
                    authorized_source_ids=sorted(valid_sids),
                    investigation_id=investigation_id,
                )
                if valid_sids
                else pd.DataFrame()
            )
        else:
            cross_camera_links = _safe(cross_camera_linking._get_links_global_internal, active_events_only=True)
        if not cross_camera_links.empty:
            mask = pd.Series(True, index=cross_camera_links.index)
            if "event_a" in cross_camera_links.columns and "event_b" in cross_camera_links.columns:
                mask &= (
                    cross_camera_links["event_a"].astype(str).isin(valid_eids)
                    & cross_camera_links["event_b"].astype(str).isin(valid_eids)
                )
            cross_camera_links = cross_camera_links[mask].copy()

        track_associations = _safe(_associations)
        if not track_associations.empty and {"source_a", "source_b"}.issubset(track_associations.columns):
            track_associations = track_associations[
                track_associations["source_a"].astype(str).isin(valid_sids)
                & track_associations["source_b"].astype(str).isin(valid_sids)
            ].copy()

    cross_modal = _safe(cross_modal_correlation.get_cross_modal_relationships)
    if not cross_modal.empty:
        mask = pd.Series(True, index=cross_modal.index)
        if {"source_observation", "target_observation"}.issubset(cross_modal.columns):
            mask &= (
                cross_modal["source_observation"].astype(str).isin(valid_oids)
                & cross_modal["target_observation"].astype(str).isin(valid_oids)
            )
        if investigation_id and "investigation_id" in cross_modal.columns:
            inv_col = cross_modal["investigation_id"].fillna("").astype(str)
            mask &= (inv_col == "") | (inv_col == str(investigation_id))
        cross_modal = cross_modal[mask].copy()

    investigator_links = _safe(db_manager.get_graph_relationships)
    if not investigator_links.empty:
        mask = pd.Series(True, index=investigator_links.index)
        if {"source_observation", "target_observation"}.issubset(investigator_links.columns):
            mask &= (
                investigator_links["source_observation"].astype(str).isin(valid_oids)
                & investigator_links["target_observation"].astype(str).isin(valid_oids)
            )
        if investigation_id and "investigation_id" in investigator_links.columns:
            inv_col = investigator_links["investigation_id"].fillna("").astype(str)
            mask &= (inv_col == "") | (inv_col == str(investigation_id))
        investigator_links = investigator_links[mask].copy()

    reconstructions: List[Dict[str, Any]] = []
    if investigation_id:
        try:
            from services.reconstruction import reconstruction_registry as REG

            own = {str(s["source_id"]) for s in sources}
            # Only references whose recordings all belong to this case; in single-source mode, those using it.
            reconstructions = [r for r in REG.reconstructions(investigation_id)
                               if set(r.get("sources") or []) <= own
                               and (not source_id or str(source_id) in (r.get("sources") or []))]
        except Exception:      # the registry is optional; the graph never fails because of it
            reconstructions = []

    def _optional(fn, *args) -> List[Dict[str, Any]]:
        try:
            return list(fn(*args) or [])
        except Exception as exc:  # an optional record store must never break the graph
            log.warning("graph input %s unavailable: %s", getattr(fn, "__name__", fn), exc)
            return []

    # Records about the case's files; loaded only for a case (none of these tables can be scoped otherwise).
    examinations: List[Dict[str, Any]] = []
    protect_alerts: List[Dict[str, Any]] = []
    find_searches: List[Dict[str, Any]] = []
    if investigation_id:
        examinations = _optional(_case_examinations, str(investigation_id), sources)
        protect_alerts = _optional(_case_protect_alerts, str(investigation_id), sources, source_id)
        find_searches = _optional(_case_find_searches, str(investigation_id), sources)

    # Anonymous communication inputs: derived files of the case's own recordings only (case-scoped like the
    # records above). Similarity pairs need two recordings, so a single-recording graph has none.
    speakers: List[Dict[str, Any]] = []
    call_reports: List[Dict[str, Any]] = []
    speaker_similarity: List[Dict[str, Any]] = []
    comms_rejected: List[Dict[str, Any]] = []
    if investigation_id:
        def _pair(fn, *args):
            try:
                return fn(*args)
            except Exception as exc:   # a missing or unreadable derived file must never break the graph
                log.warning("graph input %s unavailable: %s", getattr(fn, "__name__", fn), exc)
                return [], []

        speakers, rejected_spk = _pair(_case_speakers, str(investigation_id), sources)
        call_reports, rejected_rep = _pair(_case_call_reports, str(investigation_id), sources)
        comms_rejected = list(rejected_spk) + list(rejected_rep)
        if not source_id:
            speaker_similarity = _optional(_case_speaker_similarity, str(investigation_id), speakers)

    return CaseData(
        sources=sources,
        observations=observations,
        events=events,
        event_members=event_members,
        cross_camera_links=cross_camera_links,
        cross_modal=cross_modal,
        investigator_links=investigator_links,
        track_associations=track_associations,
        reconstructions=reconstructions,
        examinations=examinations,
        protect_alerts=protect_alerts,
        find_searches=find_searches,
        speakers=speakers,
        call_reports=call_reports,
        speaker_similarity=speaker_similarity,
        comms_rejected=comms_rejected,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _num(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(v) else v


def _txt(value, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    return s if s else default


def _iso(dt) -> str:
    return dt.isoformat(sep=" ", timespec="seconds") if dt is not None else ""


def _is_tracked(track_id: str) -> bool:
    return track_id not in ("", "Untracked", "Not applicable", "nan", "None")


class _Builder:
    def __init__(self, data: CaseData):
        self.data = data
        self.G = nx.MultiDiGraph()
        self.tb = Timebase.from_sources(data.sources)
        self.sources_by_id = {str(s["source_id"]): s for s in data.sources}
        self.contradictions: List[Dict[str, Any]] = []
        self.broken_references: List[Dict[str, Any]] = []

    # -- primitives ------------------------------------------------------
    def node(self, node_id: str, **attrs) -> str:
        if node_id in self.G:
            self.G.nodes[node_id].update({k: v for k, v in attrs.items() if v not in (None, "")})
        else:
            self.G.add_node(node_id, **attrs)
        return node_id

    def edge(self, u: str, v: str, relation: str, *, confidence: Optional[float] = None, reasoning: str, origin: str,
             status: str = "System", provenance: Iterable[str] = (), basis: str = "", **extra) -> None:
        if u == v:
            return
        u_ok, v_ok = u in self.G, v in self.G
        if not u_ok or not v_ok:
            missing = "both" if (not u_ok and not v_ok) else ("source" if not u_ok else "target")
            self.broken_references.append({
                "relation": relation,
                "from_node": u,
                "to_node": v,
                "missing": missing,
                "origin": origin,
                "status": status,
                "provenance": list(provenance),
                "reasoning": reasoning,
            })
            return
        key = f"{relation}:{extra.pop('key_suffix', '')}"
        if self.G.has_edge(u, v, key=key):
            return
        conf_val = None if confidence is None else round(float(max(0.0, min(1.0, confidence))), 3)
        self.G.add_edge(
            u, v, key=key, relation=relation, confidence=conf_val,
            reasoning=reasoning, origin=origin, status=status, provenance=list(provenance), basis=basis, **extra,
        )

    def timing(self, source_id: str, t_start: Optional[float], t_end: Optional[float]) -> Dict[str, Any]:
        abs_s = self.tb.to_absolute(source_id, t_start)
        abs_e = self.tb.to_absolute(source_id, t_end if t_end is not None else t_start)
        return {
            "t_start": t_start, "t_end": t_end if t_end is not None else t_start,
            "abs_start": _iso(abs_s), "abs_end": _iso(abs_e),
            "clock": "anchored" if abs_s is not None else ("source-relative" if t_start is not None else "none"),
        }

    # -- R1: evidence registry -------------------------------------------
    def add_reconstructions(self) -> None:
        """Durable 3D reconstruction references, linked to the recordings they were built from (KI-14).

        A reconstruction is a derived visualisation: its node has no epistemic class of its own (its contents carry
        OBSERVED / ESTIMATED / INFERRED / HYPOTHETICAL labels inside the scene), and VISUALISED_IN is a structural
        relation that paths, communities and centrality ignore.
        """
        for r in self.data.reconstructions:
            ref = str(r.get("stable_id") or "")
            if not ref:
                continue
            node = self.node(f"r3d:{ref}", type=S.RECONSTRUCTION, label=f"3D {ref}"[:40], stable_id=ref,
                             title=_txt(r.get("title")), latest_version=r.get("latest_version"),
                             versions=r.get("versions"), content_id=_txt(r.get("latest_content_id")),
                             recorded_at=_txt(r.get("recorded_at")), status="Derived visualisation",
                             # Positions in a reconstruction are computed from detections: ESTIMATED, never OBSERVED.
                             epistemic_class="ESTIMATED",
                             note="A visualisation built from these recordings; not evidence.")
            for sid in r.get("sources") or []:
                self.edge(f"src:{sid}", node, "VISUALISED_IN", confidence=None, origin=S.ORIGIN_REGISTRY,
                          status="System", provenance=[ref, _txt(r.get("latest_content_id"))],
                          reasoning=f"Recording used to build reconstruction {ref} (version {r.get('latest_version')}).",
                          key_suffix=ref)

    def add_examinations(self) -> None:
        """Latest forensic examination of each recording (structural record about the file, never evidence).

        The assessment is kept verbatim (NO_ANOMALY / POTENTIAL_TAMPERING / HIGH_CONCERN / INCONCLUSIVE) and is an
        indicator, not proof. The node's review status is the examination's own review; its class stays INFERRED.
        """
        for e in self.data.examinations:
            eid, sid = _txt(e.get("exam_id")), _txt(e.get("source_id"))
            if not eid or not sid:
                continue
            assessment, status = _txt(e.get("assessment")), _txt(e.get("status"), "UNKNOWN")
            hash_status = _txt(e.get("hash_status"), "not recorded")
            reason = _txt(e.get("assessment_reason"))
            node = self.node(
                f"fx:{eid}", type=S.EXAMINATION, label=f"Exam: {assessment or status}"[:40], exam_id=eid,
                source_id=sid, exam_context=_txt(e.get("context")), exam_status=status, assessment=assessment,
                assessment_reason=reason, hash_status=hash_status,
                sha256_at_intake=_txt(e.get("sha256_at_intake")), sha256_verified=_txt(e.get("sha256_verified")),
                created_at=_txt(e.get("created_at")), finished_at=_txt(e.get("finished_at")),
                engine_version=_txt(e.get("engine_version")), findings_count=_txt(e.get("findings_count")),
                simulation="yes" if _txt(e.get("is_simulation")) in ("1", "True", "1.0") else "no",
                status=_txt(e.get("review_status"), "Pending"), epistemic_class="INFERRED",
                note="An indicator about the file, not proof; says nothing about the incident.",
                description=(f"Latest forensic examination {eid} of this recording ({_txt(e.get('context'))}, {status}). "
                             f"Assessment: {assessment or 'none yet'}" + (f" ({reason})" if reason else "")
                             + f". Hash check: {hash_status}. An indicator about the file, not proof; "
                               "says nothing about the incident."),
            )
            self.edge(f"src:{sid}", node, "EXAMINED_BY", confidence=None, origin=S.ORIGIN_REGISTRY, status="System",
                      provenance=[eid, sid],
                      reasoning=(f"Forensic examination {eid} was run on this file (linked by its "
                                 f"{_txt(e.get('link_basis'), 'record')}); latest examination of the recording."),
                      key_suffix=eid)

    def add_protect_alerts(self) -> None:
        """PROTECT alerts imported into this case, linked to the recordings their snapshot / clip became.

        A rule-based candidate raised by a monitoring rule over detector output: never a confirmed incident.
        """
        for a in self.data.protect_alerts:
            aid = _txt(a.get("alert_id"))
            if not aid:
                continue
            sim = _txt(a.get("is_simulation")) == "yes"
            title = _txt(a.get("title"))
            short = title[len("[SIMULATION]"):].strip() if title.upper().startswith("[SIMULATION]") else title
            node = self.node(
                f"alert:{aid}", type=S.ALERT,
                label=f"{'Simulation alert' if sim else 'Alert'} (candidate): {short}"[:40], alert_id=aid,
                title=title, rule_id=_txt(a.get("rule_id")), priority=_txt(a.get("priority")),
                category=_txt(a.get("category")), camera_id=_txt(a.get("camera_id")),
                alert_time=_txt(a.get("timestamp_str")), incident_id=_txt(a.get("incident_id")),
                alert_status=_txt(a.get("status")), status=_txt(a.get("status"), "NEW"),
                simulation="yes" if sim else "no", epistemic_class="INFERRED",
                note="Rule-based alert (candidate); not a confirmed incident.",
                description=(f"Rule-based alert (candidate){' from a SIMULATION' if sim else ''}, PROTECT rule "
                             f"{_txt(a.get('rule_id'), 'unspecified')}; raised over detector output, not a confirmed "
                             f"incident. Alert text: {_txt(a.get('description'))}"),
            )
            for sid in a.get("linked_sources") or []:
                kind = "clip" if str(sid).startswith("PRT-CLIP-") else "snapshot"
                self.edge(node, f"src:{sid}", "IMPORTED_AS", confidence=None, origin=S.ORIGIN_REGISTRY,
                          status="System", provenance=[aid, sid],
                          reasoning=(f"The {kind} of PROTECT alert {aid} was imported into this case as recording "
                                     f"{sid}. The alert is a rule-based candidate"
                                     + (" from a simulation." if sim else ".")),
                          key_suffix=sid)

    def add_find_searches(self) -> None:
        """FIND searches the case imported from (custody record). The sightings are already observations
        ``FIND-<appearance_id>`` of the recording; nothing here duplicates them."""
        for f in self.data.find_searches:
            srch, sid = _txt(f.get("search_id")), _txt(f.get("source_id"))
            if not srch or not sid:
                continue
            query = _txt(f.get("query"))
            node = self.node(
                f"findsearch:{srch}", type=S.FIND_SEARCH, label=f"FIND search: {query or srch}"[:40], search_id=srch,
                query=query, environment=_txt(f.get("environment")),
                sightings_recorded=_txt(f.get("sightings_recorded")), status="Not applicable (search record)",
                epistemic_class="ESTIMATED",
                note="A search record; its sightings are detector output (Pending observations), not identifications.",
                description=(f"FIND object search {srch}" + (f" for '{query}'" if query else "")
                             + ". Its sightings were imported as observations of the linked recording; "
                               "the search itself is not evidence."),
            )
            events = [e for e in (f.get("custody_events") or []) if e]
            self.edge(f"src:{sid}", node, "IMPORTED_FROM_FIND", confidence=None, origin=S.ORIGIN_REGISTRY,
                      status="System", provenance=[srch, sid] + events,
                      reasoning=(f"Custody record {', '.join(events) or '-'} states this recording was imported "
                                 f"from FIND search {srch}."),
                      key_suffix=srch)

    def add_registry(self) -> None:
        for src in self.data.sources:
            sid = str(src["source_id"])
            modality = src.get("modality", "CCTV")
            ntype = {"CCTV": S.VIDEO, "Audio": S.AUDIO, "Photo": S.IMAGE}.get(modality, S.VIDEO)
            src_node = self.node(
                f"src:{sid}", type=ntype, label=_txt(src.get("source_name"), sid)[:40],
                source_id=sid, camera_id=_txt(src.get("camera_id")), modality=modality,
                sha256=_txt(src.get("sha256_hash")), file_path=_txt(src.get("file_path")),
                uploaded=_txt(src.get("upload_time")), recorded_start=_txt(src.get("recorded_start")),
                location=_txt(src.get("location")), duration=_num(src.get("duration_seconds")),
                **self.timing(sid, 0.0, _num(src.get("duration_seconds")) or 0.0),
            )
            if modality == "CCTV":
                cam_id = _txt(src.get("camera_id"), "UNASSIGNED")
                cam = self.node(f"cam:{cam_id}", type=S.CAMERA, label=cam_id, camera_id=cam_id)
                self.edge(src_node, cam, "CAPTURED_BY", confidence=None, origin=S.ORIGIN_REGISTRY,
                          reasoning=f"Evidence registry assigns this recording to camera {cam_id}.",
                          provenance=[sid])
                loc = _txt(src.get("location"))
                if loc:
                    self.G.nodes[cam]["location"] = loc
                    loc_node = self.node(f"loc:{loc.lower()}", type=S.LOCATION, label=loc)
                    self.edge(cam, loc_node, "LOCATED_NEAR", confidence=None, origin=S.ORIGIN_REGISTRY,
                              reasoning=f"Investigator recorded camera {cam_id} location as '{loc}'.",
                              provenance=[sid])

    # -- R2/R3: observations, transcripts and tracks ----------------------
    def add_observations(self) -> None:
        df = self.data.observations
        if df is None or df.empty:
            return
        tracks: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in df.to_dict("records"):
            oid = _txt(row.get("Observation ID"))
            if not oid:
                continue
            sid = _txt(row.get("Source ID"))
            modality = _txt(row.get("Modality"), "CCTV")
            obj = _txt(row.get("Object"), "unknown")
            t0 = _num(row.get("Timestamp (seconds)"))
            t1 = _num(row.get("Segment End (seconds)"))
            is_speech = modality == "Audio"
            attrs = dict(
                type=S.TRANSCRIPT if is_speech else S.OBSERVATION,
                label=(f"Speech {_txt(row.get('Timestamp'))}" if is_speech else f"{obj} {_txt(row.get('Timestamp'))}"),
                observation_id=oid, source_id=sid, modality=modality, object_class=obj,
                category="Speech" if is_speech else S.entity_type_for_class(obj),
                camera_id=_txt(row.get("Camera ID")), timestamp=_txt(row.get("Timestamp")),
                confidence=_num(row.get("Confidence")), status=_txt(row.get("Review Status"), "Pending"),
                review_notes=_txt(row.get("Review Notes")), evidence_path=_txt(row.get("Evidence Path")),
                bbox=_txt(row.get("Bounding Box")), track_id=_txt(row.get("Track ID")),
                text=_txt(row.get("English Translation")) or _txt(row.get("Original Transcript")),
                original_text=_txt(row.get("Original Transcript")), language=_txt(row.get("Detected Language")),
                description=_txt(row.get("Observation")),
                **self.timing(sid, t0, t1),
            )
            obs = self.node(f"obs:{oid}", **attrs)
            src_node = f"src:{sid}"
            if src_node in self.G:
                conf = _num(row.get("Confidence"))
                self.edge(obs, src_node, "DETECTED_IN", confidence=None, origin=S.ORIGIN_REGISTRY,
                          reasoning=("Speech segment transcribed from this audio track." if is_speech else
                                     f"YOLO detected '{obj}'" + (f" with {conf:.0%} confidence" if conf is not None else "")
                                     + " in this source."),
                          provenance=[oid, sid])
            track_id = attrs["track_id"]
            if modality == "CCTV" and _is_tracked(track_id):
                tracks[f"trk:{sid}:{track_id}"].append(attrs)

        for trk_id, members in tracks.items():
            classes = Counter(m["object_class"] for m in members)
            obj = classes.most_common(1)[0][0]
            sid = members[0]["source_id"]
            times = [m["t_start"] for m in members if m["t_start"] is not None]
            confs = [m["confidence"] for m in members if m["confidence"] is not None]
            best = max(members, key=lambda m: m["confidence"] or 0.0)
            statuses = Counter(m["status"] for m in members)
            t0, t1 = (min(times), max(times)) if times else (None, None)
            raw_track = members[0]["track_id"]
            node_attrs = dict(
                type=S.entity_type_for_class(obj), label=f"{obj} {S.short_track(raw_track)}",
                object_class=obj, category=S.entity_type_for_class(obj), source_id=sid, track_id=raw_track,
                camera_id=members[0]["camera_id"], observation_count=len(members),
                confidence=round(sum(confs) / len(confs), 3) if confs else None,
                evidence_path=best["evidence_path"], bbox=best["bbox"], best_observation=best["observation_id"],
                status_summary=dict(statuses), status=("Approved" if statuses.get("Approved") else
                                                       "Rejected" if statuses.get("Rejected") == len(members) else "Pending"),
                **self.timing(sid, t0, t1),
            )
            crop = appearance.load_crop(best["evidence_path"], best["bbox"])
            if crop is not None:
                colour, share = appearance.dominant_colour(crop)
                node_attrs.update(dominant_colour=colour, dominant_colour_share=round(share, 2))
            trk = self.node(trk_id, **node_attrs)
            for m in members:
                self.edge(f"obs:{m['observation_id']}", trk, "SAME_TRACK", confidence=None, origin=S.ORIGIN_RULE,
                          reasoning=f"ByteTrack assigned track {raw_track} within source {sid}. "
                                    "Tracker continuity is algorithmic and can switch IDs under occlusion.",
                          provenance=[m["observation_id"]])
            cam_node = f"cam:{members[0]['camera_id']}"
            if cam_node in self.G:
                span = f"{t0:.1f}s-{t1:.1f}s" if t0 is not None else "unknown time"
                self.edge(trk, cam_node, "APPEARED_AT", confidence=None, origin=S.ORIGIN_RULE,
                          reasoning=f"{len(members)} sampled detection(s) of this track on {members[0]['camera_id']} ({span}).",
                          provenance=[m["observation_id"] for m in members], t_start=t0, t_end=t1)

    # -- R4: events --------------------------------------------------------
    def add_events(self) -> None:
        ev = self.data.events
        if ev is None or ev.empty:
            return
        members = defaultdict(list)
        if self.data.event_members is not None and not self.data.event_members.empty:
            for r in self.data.event_members.to_dict("records"):
                members[str(r["event_id"])].append(str(r["observation_id"]))
        for r in ev.to_dict("records"):
            eid = str(r["event_id"])
            sid = _txt(r.get("source_id"))
            t0, t1 = _num(r.get("start_seconds")), _num(r.get("end_seconds"))
            src = self.sources_by_id.get(sid, {})
            evt = self.node(
                f"evt:{eid}", type=S.EVENT, label=_txt(r.get("event_title"), "Event")[:32], event_id=eid,
                source_id=sid, camera_id=_txt(src.get("camera_id")), object_class=_txt(r.get("object_category")),
                category=S.entity_type_for_class(_txt(r.get("object_category"))),
                confidence=_num(r.get("average_confidence")), status=_txt(r.get("review_status"), "Pending"),
                description=_txt(r.get("event_explanation")), observation_count=int(_num(r.get("observation_count")) or 0),
                **self.timing(sid, t0, t1),
            )
            linked_tracks = set()
            for oid in members.get(eid, []):
                obs = f"obs:{oid}"
                if obs not in self.G:
                    continue
                self.edge(obs, evt, "ASSOCIATED_WITH_EVENT", confidence=None, origin=S.ORIGIN_RULE,
                          reasoning="Observation was grouped into this candidate event by the event "
                                    "reconstruction engine (same track, gaps within the configured limit).",
                          provenance=[oid, eid])
                trk = self.G.nodes[obs].get("track_id")
                if trk and _is_tracked(trk):
                    linked_tracks.add(f"trk:{sid}:{trk}")
            for trk in linked_tracks:
                self.edge(trk, evt, "ASSOCIATED_WITH_EVENT", confidence=None, origin=S.ORIGIN_RULE,
                          reasoning="Tracked entity is the subject of this candidate event.", provenance=[eid])

    # -- R5: chronology & overlap between events ----------------------------
    def add_event_chronology(self) -> None:
        events = [n for n, d in self.G.nodes(data=True) if d["type"] == S.EVENT and d.get("t_start") is not None]
        for a in events:
            da = self.G.nodes[a]
            nearest: Optional[Tuple[float, str, str]] = None
            for b in events:
                if a == b:
                    continue
                db = self.G.nodes[b]
                cmp = self.tb.compare_intervals(da["source_id"], da["t_start"], da["t_end"],
                                                db["source_id"], db["t_start"], db["t_end"])
                if cmp is None:
                    continue
                order, secs, basis = cmp
                if order == "overlaps" or (order == "a_before_b" and secs <= TEMPORAL_OVERLAP_SLACK_S):
                    if a < b:  # one undirected fact, stored once
                        self.edge(a, b, "TEMPORALLY_OVERLAPS", confidence=None,
                                  origin=S.ORIGIN_RULE, basis=basis, provenance=[da["event_id"], db["event_id"]],
                                  reasoning=f"Event intervals overlap by {max(secs, 0):.1f}s ({basis}; slack "
                                            f"{TEMPORAL_OVERLAP_SLACK_S:.0f}s).")
                elif order == "a_before_b" and secs <= EVENT_CHRONOLOGY_MAX_GAP_S:
                    if nearest is None or secs < nearest[0]:
                        nearest = (secs, b, basis)
            if nearest:
                secs, b, basis = nearest
                self.edge(a, b, "APPEARED_BEFORE", confidence=None,
                          origin=S.ORIGIN_RULE, basis=basis, gap_seconds=round(secs, 2),
                          provenance=[da["event_id"], self.G.nodes[b]["event_id"]],
                          reasoning=f"Next comparable event begins {secs:.1f}s after this one ends ({basis}). "
                                    f"Only the nearest successor within {EVENT_CHRONOLOGY_MAX_GAP_S:.0f}s is linked.")

    # -- R6: cross-camera association between tracks -------------------------
    @staticmethod
    def _sync_state(src_a: Dict[str, Any], src_b: Dict[str, Any], raw_basis: str) -> str:
        """Classify cross-camera clock synchronization without treating assumed/unknown as verified."""
        b = (raw_basis or "").strip()
        bu = b.upper()
        if bu in ("VERIFIED_SYNCHRONIZED", "NOT_SYNCHRONIZED", "ASSUMED_SYNCHRONIZED", "UNKNOWN"):
            return bu
        if b == "shared-clock":
            return "VERIFIED_SYNCHRONIZED"
        sa_sync = str(src_a.get("sync_status") or "").strip().upper()
        sb_sync = str(src_b.get("sync_status") or "").strip().upper()
        if sa_sync == "NOT_SYNCHRONIZED" or sb_sync == "NOT_SYNCHRONIZED":
            return "NOT_SYNCHRONIZED"
        if b == "anchored":
            if sa_sync == "VERIFIED_SYNCHRONIZED" and sb_sync == "VERIFIED_SYNCHRONIZED":
                return "VERIFIED_SYNCHRONIZED"
            return "ASSUMED_SYNCHRONIZED"
        return "UNKNOWN"

    def add_cross_camera(self) -> None:
        """Cross-camera links come from the association service (OSNet appearance + transit
        constraints), stored with their review status. Rejected proposals are excluded.

        CROSSED_CAMERA is emitted ONLY when:
        - review_status == 'Approved'
        - temporal order is strictly directed ('a_before_b' or 'b_before_a', never overlap)
        - transit_ok is explicitly True with a configured transit model (not unconfigured fallback)
        - synchronization state is VERIFIED_SYNCHRONIZED
        - both tracks have supporting observations in the graph
        Otherwise, the relationship remains POSSIBLY_SAME_OBJECT.
        """
        df = self.data.track_associations
        if df is None or df.empty:
            return
        for r in df.to_dict("records"):
            status = _txt(r.get("review_status"), "Pending")
            if status == "Rejected":
                continue
            a = f"trk:{r['source_a']}:{r['track_a']}"
            b = f"trk:{r['source_b']}:{r['track_b']}"
            order = _txt(r.get("time_order"), "unknown")
            transit_ok = r.get("transit_ok")
            transit_ok = None if transit_ok is None or pd.isna(transit_ok) else bool(transit_ok)
            raw_basis = _txt(r.get("time_basis"))
            src_a = self.sources_by_id.get(str(r.get("source_a") or ""), {})
            src_b = self.sources_by_id.get(str(r.get("source_b") or ""), {})
            sync_state = self._sync_state(src_a, src_b, raw_basis)
            window_configured = r.get("transit_window_configured")
            window_ok = True if window_configured is None or pd.isna(window_configured) else bool(window_configured)
            reasoning_txt = _txt(r.get("reasoning"))
            if "default window" in reasoning_txt.lower() or "no configured camera-pair" in reasoning_txt.lower():
                window_ok = False
            both_supported = (
                a in self.G and b in self.G
                and (self.G.nodes[a].get("observation_count") or 0) >= 1
                and (self.G.nodes[b].get("observation_count") or 0) >= 1
            )
            if (
                status == "Approved"
                and order in ("a_before_b", "b_before_a")
                and transit_ok is True
                and window_ok
                and sync_state == "VERIFIED_SYNCHRONIZED"
                and both_supported
            ):
                rel = "CROSSED_CAMERA"
                if order == "b_before_a":
                    a, b = b, a
            else:
                rel = "POSSIBLY_SAME_OBJECT"
            self.edge(a, b, rel, confidence=_num(r.get("appearance_similarity")), origin=S.ORIGIN_AI,
                      status=status, basis=sync_state, key_suffix=_txt(r.get("association_id")),
                      provenance=[_txt(r.get("association_id"))], band=_txt(r.get("band")),
                      appearance_similarity=_num(r.get("appearance_similarity")),
                      gap_seconds=_num(r.get("time_gap_seconds")), transit_ok=transit_ok,
                      sync_state=sync_state,
                      reasoning=f"[{_txt(r.get('band'))} | sync:{sync_state}] {reasoning_txt}")

    # -- R7/R8: audio <-> visual ---------------------------------------------
    def add_audio_visual(self) -> None:
        from services.correlation.cross_modal_correlation import transcript_mentions_object

        transcripts = [n for n, d in self.G.nodes(data=True) if d["type"] == S.TRANSCRIPT and d.get("t_start") is not None]
        visuals = [n for n, d in self.G.nodes(data=True)
                   if d.get("t_start") is not None and (
                       (n.startswith("trk:")) or
                       (d["type"] == S.OBSERVATION and d.get("modality") == "CCTV" and not _is_tracked(d.get("track_id", ""))))]
        for t in transcripts:
            dt = self.G.nodes[t]
            text = f"{dt.get('original_text', '')} {dt.get('text', '')}"
            for v in visuals:
                dv = self.G.nodes[v]
                cmp = self.tb.compare_intervals(dt["source_id"], dt["t_start"] - HEARD_DURING_WINDOW_S,
                                                dt["t_end"] + HEARD_DURING_WINDOW_S,
                                                dv["source_id"], dv["t_start"], dv["t_end"])
                if cmp is None or cmp[0] != "overlaps":
                    continue
                basis = cmp[2]
                self.edge(t, v, "HEARD_DURING", confidence=None, origin=S.ORIGIN_RULE, basis=basis,
                          provenance=[dt["observation_id"], dv.get("best_observation") or dv.get("observation_id", "")],
                          reasoning=f"Speech at {dt.get('timestamp')} overlaps the visual evidence within "
                                    f"±{HEARD_DURING_WINDOW_S:.0f}s ({basis}).")
                matches = transcript_mentions_object(text, dv.get("object_class", "")) if text.strip() else []
                if matches:
                    self.edge(t, v, "SUPPORTS", confidence=None, origin=S.ORIGIN_RULE, basis=basis,
                              matched_terms=matches,
                              provenance=[dt["observation_id"], dv.get("best_observation") or dv.get("observation_id", "")],
                              reasoning=f"Speech mentions '{', '.join(matches)}' while a '{dv.get('object_class')}' "
                                        f"is visible ({basis}). The speaker may still refer to a different object.")

    # -- R9/R10: stored proposals and investigator decisions -----------------
    def add_stored_relationships(self) -> None:
        cm = self.data.cross_modal
        if cm is not None and not cm.empty:
            for r in cm.to_dict("records"):
                rel = CROSS_MODAL_MAP.get(_txt(r.get("relationship_type")))
                status = _txt(r.get("status"), "Pending")
                if rel is None or status == "Rejected":
                    continue
                u = f"obs:{_txt(r.get('source_observation'))}"
                v = f"obs:{_txt(r.get('target_observation'))}"
                basis = ""
                if rel == "TEMPORALLY_OVERLAPS" and u in self.G and v in self.G:
                    du, dv = self.G.nodes[u], self.G.nodes[v]
                    cmp = self.tb.compare_intervals(
                        du.get("source_id", ""), du.get("t_start"), du.get("t_end") or du.get("t_start"),
                        dv.get("source_id", ""), dv.get("t_start"), dv.get("t_end") or dv.get("t_start"),
                    )
                    if cmp is None:
                        rel = "UNRESOLVED_RELATIONSHIP"
                        basis = "UNKNOWN"
                    else:
                        basis = cmp[2]
                self.edge(u, v, rel, basis=basis,
                          confidence=_num(r.get("confidence")), origin=S.ORIGIN_AI, status=status,
                          key_suffix=_txt(r.get("relationship_id")),
                          reasoning=_txt(r.get("explanation"), "Stored cross-modal proposal."),
                          provenance=[_txt(r.get("relationship_id"))], record_type=_txt(r.get("relationship_type")))

        links = self.data.cross_camera_links
        if links is not None and not links.empty:
            for r in links.to_dict("records"):
                status = _txt(r.get("review_status"), "Pending")
                if status == "Rejected":
                    continue
                src_a = self.sources_by_id.get(str(r.get("source_a") or ""), {})
                src_b = self.sources_by_id.get(str(r.get("source_b") or ""), {})
                sync_state = self._sync_state(src_a, src_b, _txt(r.get("time_basis")))
                self.edge(f"evt:{_txt(r.get('event_a'))}", f"evt:{_txt(r.get('event_b'))}", "POSSIBLY_SAME_OBJECT",
                          confidence=_num(r.get("appearance_similarity")) or _num(r.get("confidence")),
                          origin=S.ORIGIN_AI, status=status, basis=sync_state, sync_state=sync_state,
                          key_suffix=_txt(r.get("link_id")), provenance=[_txt(r.get("link_id"))],
                          gap_seconds=_num(r.get("time_gap_seconds")),
                          reasoning=_txt(r.get("explanation"), "Cross-camera link proposal."))

        inv = self.data.investigator_links
        if inv is not None and not inv.empty:
            for r in inv.to_dict("records"):
                rel = _investigator_relation(_txt(r.get("relationship_type")))
                status = _txt(r.get("status"), "Pending")
                if rel is None or status == "Rejected":
                    continue
                u = f"obs:{_txt(r.get('source_observation'))}"
                v = f"obs:{_txt(r.get('target_observation'))}"
                basis = ""
                if rel == "TEMPORALLY_OVERLAPS" and u in self.G and v in self.G:
                    du, dv = self.G.nodes[u], self.G.nodes[v]
                    cmp = self.tb.compare_intervals(
                        du.get("source_id", ""), du.get("t_start"), du.get("t_end") or du.get("t_start"),
                        dv.get("source_id", ""), dv.get("t_start"), dv.get("t_end") or dv.get("t_start"),
                    )
                    if cmp is None:
                        rel = "UNRESOLVED_RELATIONSHIP"
                        basis = "UNKNOWN"
                    else:
                        basis = cmp[2]
                self.edge(u, v, rel, basis=basis,
                          confidence=_num(r.get("confidence")), origin=S.ORIGIN_INVESTIGATOR, status=status,
                          key_suffix=_txt(r.get("relationship_id")), provenance=[_txt(r.get("relationship_id"))],
                          record_type=_txt(r.get("relationship_type")),
                          reasoning=_txt(r.get("explanation"), "Investigator-recorded relationship.")
                          + (f" Notes: {_txt(r.get('reviewer_notes'))}" if _txt(r.get("reviewer_notes")) else ""))

    # -- contradiction detection ---------------------------------------------
    def _entity_view(self, n: str) -> Dict[str, Any]:
        d = self.G.nodes[n]
        loc = ""
        cam = d.get("camera_id", "")
        if cam and f"cam:{cam}" in self.G:
            loc = self.G.nodes[f"cam:{cam}"].get("location", "")
        return {"source_id": d.get("source_id", ""), "t_start": d.get("t_start"), "t_end": d.get("t_end"),
                "camera_id": cam, "location": loc, "object_class": d.get("object_class", ""),
                "category": d.get("category", "")}

    def _contradict(self, a: str, b: str, kind: str, reasoning: str, provenance: List[str], severity: str) -> None:
        self.contradictions.append({"kind": kind, "nodes": [a, b], "reasoning": reasoning,
                                    "severity": severity, "provenance": provenance})
        self.edge(a, b, "CONTRADICTS", confidence=None, origin=S.ORIGIN_RULE,
                  key_suffix=kind, reasoning=f"[{kind}] {reasoning}", provenance=provenance)

    def detect_contradictions(self) -> None:
        identity_edges = [(u, v, d) for u, v, d in self.G.edges(data=True) if d["relation"] in IDENTITY_RELATIONS]
        distinct_pairs = {frozenset((u, v)) for u, v, d in self.G.edges(data=True) if d["relation"] == "DISTINCT_ENTITIES"}

        for u, v, d in identity_edges:
            a, b = self._entity_view(u), self._entity_view(v)
            prov = list(d.get("provenance", []))
            # C1: one entity in two different places at the same time.
            if a["location"] and b["location"] and a["location"].lower() != b["location"].lower() \
                    and a["t_start"] is not None and b["t_start"] is not None:
                cmp = self.tb.compare_intervals(a["source_id"], a["t_start"], a["t_end"] or a["t_start"],
                                                b["source_id"], b["t_start"], b["t_end"] or b["t_start"])
                if cmp and (cmp[0] == "overlaps" or cmp[1] <= SIMULTANEITY_CONTRADICTION_S):
                    self._contradict(u, v, "location-simultaneity",
                                     f"Linked as the same object, but seen at '{a['location']}' and '{b['location']}' "
                                     f"at the same time ({cmp[2]}).", prov, "high")
            # C2: identity link between different entity categories.
            if a["category"] and b["category"] and a["category"] != b["category"] \
                    and "Speech" not in (a["category"], b["category"]):
                self._contradict(u, v, "class-mismatch",
                                 f"Linked as the same object, but classified as '{a['object_class']}' and "
                                 f"'{b['object_class']}'.", prov, "medium")
            # C3: investigator decided both "same" and "distinct" for one pair.
            if frozenset((u, v)) in distinct_pairs:
                self._contradict(u, v, "decision-conflict",
                                 "This pair is recorded both as a possible same object and as distinct entities.",
                                 prov, "high")
            # C6: an investigator approved "same object" although the timing violates the transit window.
            if d.get("status") == "Approved" and d.get("transit_ok") is False:
                self._contradict(u, v, "transit-infeasible",
                                 "Approved as the same object, but the hand-off time is outside the configured "
                                 "transit window between these cameras.", prov, "high")
            # C5: claimed transit A->B, but B happened first.
            if d["relation"] == "CROSSED_CAMERA" and d.get("origin") == S.ORIGIN_INVESTIGATOR \
                    and a["t_start"] is not None and b["t_start"] is not None:
                cmp = self.tb.compare_intervals(a["source_id"], a["t_start"], a["t_end"] or a["t_start"],
                                                b["source_id"], b["t_start"], b["t_end"] or b["t_start"])
                if cmp and cmp[0] == "b_before_a":
                    self._contradict(u, v, "temporal-order",
                                     f"Recorded as a transit from the first to the second sighting, but the second "
                                     f"occurred {cmp[1]:.1f}s earlier ({cmp[2]}).", prov, "high")

        # C4: event decision contradicts the decisions on its member observations.
        for n, d in self.G.nodes(data=True):
            if d["type"] != S.EVENT:
                continue
            member_status = [self.G.nodes[u].get("status") for u, _, e in self.G.in_edges(n, data=True)
                             if e["relation"] == "ASSOCIATED_WITH_EVENT" and self.G.nodes[u]["type"] == S.OBSERVATION]
            if not member_status:
                continue
            rejected = sum(s == "Rejected" for s in member_status)
            approved = sum(s == "Approved" for s in member_status)
            if d.get("status") == "Approved" and rejected * 2 >= len(member_status):
                bad = next(u for u, _, e in self.G.in_edges(n, data=True)
                           if e["relation"] == "ASSOCIATED_WITH_EVENT" and self.G.nodes[u].get("status") == "Rejected")
                self._contradict(bad, n, "review-conflict",
                                 f"Event is Approved, but {rejected} of {len(member_status)} member observations "
                                 "were Rejected.", [d.get("event_id", "")], "medium")
            elif d.get("status") == "Rejected" and approved:
                good = next(u for u, _, e in self.G.in_edges(n, data=True)
                            if e["relation"] == "ASSOCIATED_WITH_EVENT" and self.G.nodes[u].get("status") == "Approved")
                self._contradict(good, n, "review-conflict",
                                 f"Event is Rejected, but {approved} member observation(s) were Approved.",
                                 [d.get("event_id", "")], "low")

    # -- R2b: spoken terms heard in transcripts ----------------------------
    def add_mentions(self) -> None:
        """Link each transcript segment to the terms it contains (rule-based; see transcript_mentions).

        The vocabulary used is the one recorded with that recording's transcription (word timings),
        so the graph matches what the investigator asked Whisper to listen for.
        """
        from services.audio import transcript_mentions as TM
        from services.audio import whisper_transcriber as WT

        vocabularies: Dict[str, List[str]] = {}
        for n, d in list(self.G.nodes(data=True)):
            if d.get("type") != S.TRANSCRIPT:
                continue
            sid = d.get("source_id") or ""
            if sid not in vocabularies:
                try:
                    vocabularies[sid] = WT.read_vocabulary(sid) if sid else []
                except Exception:
                    vocabularies[sid] = []
            translation = d.get("text") if d.get("text") != d.get("original_text") else ""
            segment = {"observation_id": d.get("observation_id"), "recording": sid, "timestamp": d.get("timestamp"),
                       "original": d.get("original_text"), "translation": translation}
            for m in TM.find_mentions([segment], vocabularies[sid]):
                key = f"mention:{m['kind']}:{m['mention'].lower()}"
                self.node(key, type=S.MENTION, label=m["mention"], kind=m["kind"], epistemic_class="ESTIMATED",
                          status="System", description="Term heard in transcript text (" + m["kind"] + "). A word in "
                          "model-made text, not an identification.")
                self.edge(n, key, "MENTIONS", reasoning=f"Transcript segment contains \"{m['mention']}\" ({m['kind']}).",
                          origin=S.ORIGIN_RULE, provenance=[d.get("observation_id")], basis="transcript text")

    # -- R2c: anonymous communication (speakers, entities heard, similar voices) ----------------
    def add_speakers(self) -> None:
        """Anonymous speaker turn groups of each recording, and the transcript segments that fall in their turns.

        Speaker node ``spk:<source_id>:<label>``: one label of ONE recording's speaker file (baseline clustering or a
        recording channel), never a person; labels do not carry across recordings. ``SPOKEN_IN`` (structural) links it
        to its recording. ``SPOKEN_BY`` links a transcript segment to the label that overlaps it most
        (``speaker_segments.speaker_at``; the segment's channel decides in channel mode): an unvalidated model output,
        so origin AI proposal, status Pending (no review record exists for speaker turns), confidence None.
        """
        if not self.data.speakers:
            return
        from services.audio import speaker_segments as SS

        transcripts: Dict[str, List[str]] = defaultdict(list)
        for n, d in self.G.nodes(data=True):
            if d.get("type") == S.TRANSCRIPT and d.get("t_start") is not None:
                transcripts[str(d.get("source_id") or "")].append(n)
        for rec in self.data.speakers:
            sid = rec["source_id"]
            src_node = f"src:{sid}"
            if src_node not in self.G:
                self.broken_references.append({
                    "relation": "SPOKEN_IN", "from_node": f"spk:{sid}:*", "to_node": src_node, "missing": "target",
                    "origin": S.ORIGIN_RULE, "status": "System", "provenance": [rec["file"]],
                    "reasoning": "Speaker file of a recording that is not in this graph."})
                continue
            src = self.sources_by_id.get(sid, {})
            rec_name = _txt(src.get("source_name"), sid)
            turns: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for g in rec["segments"]:
                turns[g["speaker"]].append(g)
            for sp in rec["speakers"]:
                label = str(sp["label"])
                mine = turns.get(label, [])
                starts = [g["start"] for g in mine if g["start"] is not None]
                ends = [g["end"] for g in mine if g["end"] is not None]
                total = _num(sp.get("total_s"))
                node = self.node(
                    f"spk:{sid}:{label}", type=S.SPEAKER, label=f"{label} ({rec_name})"[:40], speaker_label=label,
                    source_id=sid, camera_id=_txt(src.get("camera_id")), recording=rec_name, mode=rec["mode"],
                    channel=sp.get("channel"), total_s=total, turns=len(mine),
                    first_turn_s=min(starts) if starts else None, last_turn_s=max(ends) if ends else None,
                    method=rec["method"], version=rec["version"], speaker_file=rec["file"],
                    created_at=rec["created_at"], status="Pending", epistemic_class="ESTIMATED", note=SPEAKER_NOTE,
                    description=(f"Anonymous speaker label '{label}' of {rec_name} only ({rec['mode']} mode, "
                                 f"{rec['version']}): {total or 0:.1f} s in {len(mine)} turn(s). {SPEAKER_NOTE} Turn "
                                 "boundaries can be off by about 0.75 s; overlapping speech is not resolved."),
                )
                self.edge(node, src_node, "SPOKEN_IN", confidence=None, origin=S.ORIGIN_RULE, status="System",
                          epistemic_class="ESTIMATED", provenance=[sid, rec["file"]],
                          reasoning=(f"Speaker file {rec['file']} ({rec['mode']} mode) lists label '{label}' for this "
                                     "recording. Valid in this recording only; not a person."),
                          key_suffix=label)
            # Turns sorted by start with a running maximum of their ends: each segment only looks at the turns that
            # can overlap it (no segments x turns scan on long recordings). Turns that do not overlap never win in
            # speaker_at, so passing only the candidates gives the same label.
            timed = sorted((g for g in rec["segments"] if g["start"] is not None and g["end"] is not None),
                           key=lambda g: g["start"])
            starts_sorted = [g["start"] for g in timed]
            max_end, running = [], float("-inf")
            for g in timed:
                running = max(running, g["end"])
                max_end.append(running)
            for t in transcripts.get(sid, []):
                d = self.G.nodes[t]
                t0 = float(d["t_start"])
                t1 = float(d["t_end"]) if d.get("t_end") is not None else t0
                m = _CHANNEL_PREFIX.match(str(d.get("description") or ""))
                channel = int(m.group(1)) if m else None
                j = bisect.bisect_left(starts_sorted, t1) - 1
                cands = []
                while j >= 0 and max_end[j] > t0:
                    cands.append(timed[j])
                    j -= 1
                cands.reverse()
                label = SS.speaker_at({"mode": rec["mode"], "segments": cands}, t0, t1, channel)
                if not label:
                    continue                      # no turn overlaps the segment: no claim is made
                overlap = sum(max(0.0, min(t1, g["end"]) - max(t0, g["start"])) for g in cands
                              if g["speaker"] == label)
                how = (f"transcribed from recording channel {channel}" if channel is not None and rec["mode"] == "channel"
                       else f"{overlap:.1f} s of the segment ({t0:.1f}-{t1:.1f} s) overlap the turns of '{label}', the "
                            "largest overlap of any label")
                # A label missing from the speaker list leaves no node: edge() reports it as a broken reference.
                self.edge(t, f"spk:{sid}:{label}", "SPOKEN_BY", confidence=None, origin=S.ORIGIN_AI, status="Pending",
                          epistemic_class="ESTIMATED", basis="same recording clock", key_suffix=label,
                          provenance=[d.get("observation_id"), rec["file"]], overlap_s=round(overlap, 2),
                          reasoning=(f"Segment {d.get('observation_id')}: {how} in speaker file {rec['file']} "
                                     f"({rec['version']}, unvalidated baseline). An anonymous label of this recording, "
                                     "not an identification; boundaries can be off by about 0.75 s."))

    def add_speaker_similarity(self) -> None:
        """POSSIBLY_SAME_VOICE between anonymous speakers of two recordings of this case (measured similarity).

        Confidence is the measured cosine similarity (``measure`` says so): uncalibrated, not a probability and not
        identity. Origin AI proposal, status Pending. One undirected fact stored once (ordered node IDs).
        """
        for p in self.data.speaker_similarity:
            if p["source_a"] not in self.sources_by_id or p["source_b"] not in self.sources_by_id \
                    or p["source_a"] == p["source_b"]:
                continue                                   # never across cases, never within one recording
            a, b = f"spk:{p['source_a']}:{p['speaker_a']}", f"spk:{p['source_b']}:{p['speaker_b']}"
            if b < a:
                a, b = b, a
            v = float(p["cosine_similarity"])
            self.edge(a, b, "POSSIBLY_SAME_VOICE", confidence=v, origin=S.ORIGIN_AI, status="Pending",
                      epistemic_class="INFERRED", basis="voice features (no clock)", key_suffix=f"{a}|{b}",
                      provenance=[f"{p['source_a']}:{p['speaker_a']}", f"{p['source_b']}:{p['speaker_b']}"],
                      similarity=v, measure="cosine similarity (uncalibrated; not a probability, not identity)",
                      threshold=p["threshold"],
                      threshold_status=("speaker_segments.HIGH_SIMILARITY_FLAG: a sorting aid for listening, not "
                                        "calibrated and not a decision threshold"),
                      note="Similarity measurement, not identity; uncalibrated.",
                      reasoning=(f"Cosine similarity {v:.4f} of the two anonymous speakers' mean voice features "
                                 f"(MFCC statistics) is at or above the review flag {float(p['threshold']):.2f}. "
                                 "Similarity measurement, not identity; uncalibrated and strongly affected by "
                                 "microphone, channel, codec and noise. Listen to both before recording any link."))

    def add_call_entities(self) -> None:
        """Entities heard in transcript segments, from the latest call-analysis report of each recording.

        Reuses the Spoken term node type (a word heard, never a person). A finding of a kind that transcript_mentions
        also produces reuses that ``mention:`` node; other kinds (names after a cue, places, organisations,
        vehicles, spoken times) get ``ent:<kind>:<normalised value>``. A node shared by several recordings is the
        communication-network view. A finding whose segment is not a transcript of that recording in this graph is
        reported as a broken reference.
        """
        if self.data.call_reports:
            from services.audio import conversation_intel as CI

            for rep in self.data.call_reports:
                sid, rfile = rep["source_id"], rep["file"]
                for e in rep["entities"]:
                    kind, value = str(e["kind"]), " ".join(str(e["value"]).split())
                    oid = _txt(e.get("observation_id"))
                    obs = f"obs:{oid}"
                    mention_id = f"mention:{kind}:{value.lower()}"
                    node_id = (mention_id if kind in _PATTERN_KINDS and mention_id in self.G
                               else f"ent:{kind}:{_norm_value(value)}")
                    od = self.G.nodes[obs] if obs in self.G else {}
                    if od.get("type") != S.TRANSCRIPT or str(od.get("source_id") or "") != sid:
                        self.broken_references.append({
                            "relation": "MENTIONS", "from_node": obs, "to_node": node_id,
                            "missing": "source" if not od else "source (not a transcript segment of this recording)",
                            "origin": S.ORIGIN_RULE, "status": "System",
                            "provenance": [oid, rfile, _txt(e.get("finding_id"))],
                            "reasoning": f"Call analysis report {rfile} cites a segment that is not in this graph."})
                        continue
                    if node_id not in self.G:
                        is_name = kind == "person name (mentioned)"
                        self.node(node_id, type=S.MENTION, label=(f"{value} (name heard)" if is_name else value)[:40],
                                  kind=kind, value=value, entity_class=CI.ENTITY_CLASS.get(kind, ""),
                                  epistemic_class="ESTIMATED", status="System", note=ENTITY_NOTE,
                                  description=(f"Heard in transcript text ({kind}), found by the call analysis rules "
                                               f"({rep['intel_version'] or 'conversation intel'}). {ENTITY_NOTE}"
                                               + (" A name heard does not identify anyone." if is_name else "")))
                    methods = set(self.G.nodes[node_id].get("call_report_methods") or [])
                    methods.add(_txt(e.get("method")))
                    self.G.nodes[node_id]["call_report_methods"] = sorted(m for m in methods if m)
                    when, excerpt = _txt(e.get("timestamp")), _txt(e.get("excerpt"))
                    self.edge(obs, node_id, "MENTIONS", origin=S.ORIGIN_RULE, basis="transcript text",
                              provenance=[oid, rfile, _txt(e.get("finding_id"))], extraction=_txt(e.get("method")),
                              reasoning=(f"Call analysis report {rfile}: {_txt(e.get('method'), 'rule')} found "
                                         f"\"{value}\" ({kind}) in this segment{(' at ' + when) if when else ''}"
                                         + (f": \"{excerpt}\"" if excerpt else "") + f". {ENTITY_NOTE}"))
        for n, d in self.G.nodes(data=True):
            if d.get("type") != S.MENTION:
                continue
            into = [u for u, _, ed in self.G.in_edges(n, data=True) if ed["relation"] == "MENTIONS"]
            d["occurrences"] = len(into)
            d["recordings"] = sorted({str(self.G.nodes[u].get("source_id") or "") for u in into} - {""})

    def add_comms_rejections(self) -> None:
        """Speaker files and call reports refused while scoping: reported, never silently dropped."""
        for r in self.data.comms_rejected:
            self.broken_references.append({
                "relation": r.get("relation", ""), "from_node": f"{r.get('input', '')}: {r.get('file', '')}",
                "to_node": f"src:{r.get('source_id', '')}", "missing": f"input rejected: {r.get('reason', '')}",
                "origin": S.ORIGIN_RULE, "status": "System", "provenance": [r.get("file", "")],
                "reasoning": f"{r.get('input', '')} {r.get('file', '')} was not used: {r.get('reason', '')}."})

    def build(self) -> "EvidenceGraph":
        self.add_registry()
        self.add_reconstructions()
        self.add_examinations()
        self.add_protect_alerts()
        self.add_find_searches()
        self.add_observations()
        self.add_mentions()
        self.add_speakers()
        self.add_speaker_similarity()
        self.add_call_entities()
        self.add_comms_rejections()
        self.add_events()
        self.add_event_chronology()
        self.add_cross_camera()
        self.add_audio_visual()
        self.add_stored_relationships()
        self.detect_contradictions()
        return EvidenceGraph(self.G, self.contradictions, self.tb, self.broken_references)


@dataclass
class EvidenceGraph:
    graph: nx.MultiDiGraph
    contradictions: List[Dict[str, Any]]
    timebase: Timebase
    broken_references: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        node_types = Counter(d["type"] for _, d in self.graph.nodes(data=True))
        relations = Counter(d["relation"] for _, _, d in self.graph.edges(data=True))
        origins = Counter(d["origin"] for _, _, d in self.graph.edges(data=True))
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": dict(node_types),
            "relations": dict(relations),
            "origins": dict(origins),
            "contradictions": len(self.contradictions),
            "broken_references": len(self.broken_references),
            "anchored_sources": len(self.timebase.anchors),
        }

    def edges_table(self) -> pd.DataFrame:
        rows = []
        for u, v, d in self.graph.edges(data=True):
            rows.append({
                "Relation": d["relation"], "From": self.graph.nodes[u].get("label", u),
                "To": self.graph.nodes[v].get("label", v), "Confidence": d["confidence"], "Origin": d["origin"],
                "Status": d["status"], "Clock": d.get("basis", ""), "Reasoning": d["reasoning"],
                "Provenance": ", ".join(str(p) for p in d.get("provenance", []) if p), "from_id": u, "to_id": v,
            })
        return pd.DataFrame(rows)


def build_evidence_graph(data: CaseData) -> EvidenceGraph:
    return _Builder(data).build()
