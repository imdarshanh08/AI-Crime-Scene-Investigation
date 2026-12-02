"""Case timeline sources: acoustic events and imported PROTECT alerts, with strict clock-basis rules.

Read only. Nothing here writes to any database.

Clock rules (see ``core/timebase.py``):

* An acoustic event is timed in seconds from the start of its own recording (source-relative). It gets an
  absolute time only when that recording has an investigator-verified start time (``recorded_start``,
  a Timebase anchor): absolute = start + offset, clock basis ``anchored``. Otherwise its clock basis is
  ``source-relative`` and it has no absolute time.
* A PROTECT alert keeps its original ``timestamp_str`` and ``timestamp_sec`` untouched. ``timestamp_str`` is the
  host wall-clock time at which the monitoring pass ran (unverified): it is not necessarily the time of the event.
  ``timestamp_sec`` is relative to the sampled stream chunk, not to any case recording. No verified anchor exists
  that ties an alert to a recording clock, so alerts are never placed on the anchored axis and never paired with
  recording times.
* Two items are compared only through ``Timebase``: same recording (shared clock) or both recordings anchored.
  A pairing within a stated window is a co-occurrence, not causation.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.config import TEMPORAL_OVERLAP_SLACK_S
from core.timebase import ANCHORED, SHARED_CLOCK, Timebase

KIND_ACOUSTIC = "acoustic_event"
KIND_ALERT = "protect_alert"

CLOCK_ANCHORED = "anchored"
CLOCK_SOURCE_RELATIVE = "source-relative"
CLOCK_PROTECT_PASS = "PROTECT pass wall clock, unverified"

CO_OCCURRENCE_LABEL = "co-occurrence, not causation"
DEFAULT_CO_OCCURRENCE_WINDOW_S = float(TEMPORAL_OVERLAP_SLACK_S)
MAX_CO_OCCURRENCE_PAIRS = 500
_NAIVE_EPOCH = datetime(1970, 1, 1)

# Labels that only describe the measured signal (no category claim) are ESTIMATED; labels that assign a sound
# category by fixed, unvalidated rules are INFERRED.
_SIGNAL_ONLY_LABELS = {"AMBIENT_NOISE_FLOOR", "UNCLASSIFIED_ACOUSTIC_TRANSIENT"}
_BASELINE_LABELS = {"AMBIENT_NOISE_FLOOR"}  # spans the whole recording: listed, never paired

ALERT_TIME_NOTE = (
    "timestamp_str is the wall-clock time of the computer when the PROTECT monitoring pass ran (not verified); "
    "it is not necessarily the time of the event. timestamp_sec is seconds into the sampled stream chunk, not "
    "into any case recording. No verified anchor links this alert to a recording clock, so it is not placed on "
    "the shared axis and not compared with recording times."
)


@dataclass(frozen=True)
class TimelineItem:
    kind: str                       # KIND_ACOUSTIC | KIND_ALERT
    item_id: str                    # "acoustic:<event_id>" | "alert:<alert_id>"
    record_id: str                  # event_id | alert_id
    label: str
    source_id: str                  # recording whose clock the offsets use ("" for alerts)
    original_time: Dict[str, Any]   # stored timestamp fields, unchanged
    offset_sec: Optional[float]     # source-relative start (alerts: None - their seconds are on a chunk clock)
    end_offset_sec: Optional[float]
    display_time: Optional[str]     # derived absolute time, only when the clock basis is anchored
    clock_basis: str
    clock_group: str                # items are comparable only within a group (see co_occurrences)
    uncertainty: str
    epistemic_class: str
    confidence_note: str
    review_status: str = ""
    is_simulation: bool = False
    pairable: bool = True
    anchor_start: str = ""          # the verified recording start used (anchored items only)
    provenance: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaseTimelineSources:
    case_id: str
    items: List[TimelineItem]
    timebase: Timebase
    notes: List[str]

    def by_basis(self, basis: str) -> List[TimelineItem]:
        return [i for i in self.items if i.clock_basis == basis]


# ------------------------------------------------------------------ helpers
def _txt(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _float(value: Any) -> Optional[float]:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _case_sources(case_id: str) -> List[Dict[str, Any]]:
    from storage import db_manager

    # include_test=True: every recording the case owns (the same set ui.case_scope.source_ids uses).
    return db_manager.get_sources_for_case(case_id, exclude_test=False)


def _protect_import_ids(alert_id: str) -> Dict[str, str]:
    """Record IDs the PROTECT import gives an alert.

    Same derivation as ``protect_engine._import_ids`` and ``evidence_graph.engine._protect_import_ids``; it is not
    imported from either so this read-only collector does not load the PROTECT video stack or the graph engine.
    ``tests/test_timeline_sources.py`` checks the three agree.
    """
    h = hashlib.sha256(str(alert_id).encode("utf-8")).hexdigest()[:16].upper()
    return {"snapshot": f"PRT-SNAP-{h}", "clip": f"PRT-CLIP-{h}", "observation": f"PRT-OBS-{h}"}


def is_simulation_alert(row: Dict[str, Any]) -> bool:
    title, cam, rule = _txt(row.get("title")), _txt(row.get("camera_id")), _txt(row.get("rule_id"))
    return title.upper().startswith("[SIMULATION]") or "SIM" in cam.upper() or "SIM" in rule.upper()


def _acoustic_confidence_note(ev: Dict[str, Any]) -> str:
    status = _txt(ev.get("confidence_status")).upper()
    label = _txt(ev.get("event_label")).upper()
    if label in _BASELINE_LABELS or status == "NOT_APPLICABLE":
        return "No confidence: baseline measurement of the recording, not a detection."
    if status in ("AVAILABLE",) and ev.get("confidence") is not None:
        return ("No model confidence: rule-based label from fixed, unvalidated thresholds. An older stored value "
                f"({ev.get('confidence')}) exists but is not a measured confidence.")
    return "No model confidence: rule-based label from fixed, unvalidated thresholds."


# ------------------------------------------------------------------ collectors
def acoustic_items(case_id: str, sources: Optional[List[Dict[str, Any]]] = None,
                   timebase: Optional[Timebase] = None) -> Tuple[List[TimelineItem], List[str]]:
    """Acoustic events of recordings registered in the case. Returns (items, notes).

    Fail closed: an empty case ID returns nothing. Events are read per recording of the case; an event row whose
    own ``investigation_id`` names another case is excluded and counted in the notes.
    """
    from storage import db_manager

    case_id = _txt(case_id)
    if not case_id:
        return [], []
    sources = _case_sources(case_id) if sources is None else sources
    timebase = Timebase.from_sources(sources) if timebase is None else timebase
    items: List[TimelineItem] = []
    notes: List[str] = []
    mismatched = 0
    for src in sources:
        sid = _txt(src.get("source_id"))
        if not sid:
            continue
        anchored = timebase.is_anchored(sid)
        start_raw = _txt(src.get("recorded_start"))
        for ev in db_manager.get_acoustic_events(source_id=sid):
            ev_case = _txt(ev.get("investigation_id"))
            if ev_case and ev_case != case_id:
                mismatched += 1
                continue
            start, end = _float(ev.get("start_sec")), _float(ev.get("end_sec"))
            if start is None:
                continue
            label = _txt(ev.get("event_label")) or "UNLABELLED"
            klass = "ESTIMATED" if label.upper() in _SIGNAL_ONLY_LABELS else "INFERRED"
            if anchored:
                abs_t = timebase.to_absolute(sid, start)
                display = abs_t.isoformat(sep=" ", timespec="milliseconds") if abs_t else None
                basis, group = CLOCK_ANCHORED, ANCHORED
                uncertainty = (f"Absolute time = verified recording start ({start_raw}) + {start:.2f} s. Accurate "
                               "only as far as the investigator verified that start; time zone not normalised. "
                               "Detection frames are 25 ms apart.")
            else:
                display = None
                basis, group = CLOCK_SOURCE_RELATIVE, f"source:{sid}"
                uncertainty = (f"Seconds from the start of recording {sid}. The recording has no verified start "
                               "time, so this has no absolute time and is comparable only with items of the same "
                               "recording.")
            items.append(TimelineItem(
                kind=KIND_ACOUSTIC,
                item_id=f"acoustic:{_txt(ev.get('event_id'))}",
                record_id=_txt(ev.get("event_id")),
                label=label,
                source_id=sid,
                original_time={"start_sec": ev.get("start_sec"), "end_sec": ev.get("end_sec")},
                offset_sec=start,
                end_offset_sec=end if end is not None else start,
                display_time=display,
                clock_basis=basis,
                clock_group=group,
                uncertainty=uncertainty,
                epistemic_class=klass,
                confidence_note=_acoustic_confidence_note(ev),
                review_status=_txt(ev.get("review_status")),
                is_simulation=False,
                pairable=label.upper() not in _BASELINE_LABELS,
                anchor_start=start_raw if anchored else "",
                provenance={"table": "acoustic_events", "event_id": _txt(ev.get("event_id")),
                            "source_id": sid, "source_name": _txt(src.get("source_name")),
                            "investigation_id": ev_case, "is_impulse": ev.get("is_impulse"),
                            "spectral_summary": _txt(ev.get("spectral_summary")),
                            "created_at": _txt(ev.get("created_at"))},
            ))
    if mismatched:
        notes.append(f"{mismatched} acoustic event record(s) of this case's recordings name another investigation "
                     "and were excluded.")
    return items, notes


def alert_items(case_id: str, sources: Optional[List[Dict[str, Any]]] = None) -> List[TimelineItem]:
    """PROTECT alerts whose ``investigation_id`` is this case (read only). Empty case ID returns nothing."""
    from storage import db_manager

    case_id = _txt(case_id)
    if not case_id:
        return []
    sources = _case_sources(case_id) if sources is None else sources
    own = {_txt(s.get("source_id")) for s in sources}
    with db_manager.get_db_connection() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM protect_alerts WHERE investigation_id = ? ORDER BY created_at, alert_id", (case_id,))]
    items: List[TimelineItem] = []
    for row in rows:
        aid = _txt(row.get("alert_id"))
        if not aid or _txt(row.get("investigation_id")) != case_id:
            continue
        sim = is_simulation_alert(row)
        ids = _protect_import_ids(aid)
        linked = [sid for sid in (ids["snapshot"], ids["clip"]) if sid in own]
        title = _txt(row.get("title"))
        note = ALERT_TIME_NOTE + (" SIMULATION: produced by the PROTECT simulation sandbox, not a live camera."
                                  if sim else "")
        items.append(TimelineItem(
            kind=KIND_ALERT,
            item_id=f"alert:{aid}",
            record_id=aid,
            label=title or _txt(row.get("rule_id")) or "PROTECT alert",
            source_id="",
            original_time={"timestamp_str": row.get("timestamp_str"), "timestamp_sec": row.get("timestamp_sec")},
            offset_sec=None,
            end_offset_sec=None,
            display_time=None,
            clock_basis=CLOCK_PROTECT_PASS,
            clock_group=f"protect-chunk:{aid}",
            uncertainty=note,
            epistemic_class="INFERRED",
            confidence_note="Rule-based candidate alert, not a confirmed incident.",
            review_status=_txt(row.get("status")),
            is_simulation=sim,
            pairable=False,
            provenance={"table": "protect_alerts", "alert_id": aid, "event_id": _txt(row.get("event_id")),
                        "camera_id": _txt(row.get("camera_id")), "rule_id": _txt(row.get("rule_id")),
                        "priority": _txt(row.get("priority")), "incident_id": _txt(row.get("incident_id")),
                        "linked_sources": linked, "created_at": _txt(row.get("created_at"))},
        ))
    return items


def collect_case_timeline(case_id: str) -> CaseTimelineSources:
    """All timeline items for one case. Empty case ID: an empty result (never "all cases")."""
    case_id = _txt(case_id)
    if not case_id:
        return CaseTimelineSources("", [], Timebase({}), ["No investigation selected."])
    sources = _case_sources(case_id)
    timebase = Timebase.from_sources(sources)
    acoustic, notes = acoustic_items(case_id, sources, timebase)
    alerts = alert_items(case_id, sources)
    return CaseTimelineSources(case_id, acoustic + alerts, timebase, notes)


# ------------------------------------------------------------------ correlation
def _timebase_from_items(items: Iterable[TimelineItem]) -> Timebase:
    anchors: Dict[str, datetime] = {}
    for it in items:
        if it.clock_basis == CLOCK_ANCHORED and it.anchor_start and it.source_id:
            try:
                anchors[it.source_id] = datetime.fromisoformat(it.anchor_start)
            except ValueError:
                continue
    return Timebase(anchors)


def co_occurrences(items: Iterable[TimelineItem], window_sec: float = DEFAULT_CO_OCCURRENCE_WINDOW_S,
                   timebase: Optional[Timebase] = None,
                   max_pairs: int = MAX_CO_OCCURRENCE_PAIRS) -> Dict[str, Any]:
    """Pair items whose clocks are comparable and whose intervals overlap or lie within ``window_sec``.

    Comparable means the same recording (shared clock) or both recordings anchored; the comparison itself goes
    through ``Timebase.compare_intervals``. Alerts, baseline measurements and items without an offset are never
    paired. Returns {"pairs": [...], "window_sec", "truncated", "label"}; ``truncated`` is True when
    ``max_pairs`` was reached.
    """
    window = max(0.0, float(window_sec))
    pool = [i for i in items if i.pairable and i.offset_sec is not None and i.source_id]
    tb = timebase if timebase is not None else _timebase_from_items(pool)

    groups: Dict[str, List[Tuple[float, float, TimelineItem]]] = {}
    for it in pool:
        start = float(it.offset_sec)
        end = float(it.end_offset_sec if it.end_offset_sec is not None else start)
        if it.clock_group == ANCHORED and it.clock_basis == CLOCK_ANCHORED and tb.is_anchored(it.source_id):
            abs_start = tb.to_absolute(it.source_id, start)
            if abs_start is None:
                continue
            # Anchors with and without a UTC offset are never compared (time zones are not normalised).
            if abs_start.tzinfo is not None:
                key, axis = f"{ANCHORED}:with-offset", abs_start.timestamp()
            else:
                key, axis = f"{ANCHORED}:local", (abs_start - _NAIVE_EPOCH).total_seconds()
        else:
            key = f"source:{it.source_id}"
            axis = start
        groups.setdefault(key, []).append((axis, axis + max(0.0, end - start), it))

    pairs: List[Dict[str, Any]] = []
    truncated = False
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda m: (m[0], m[2].item_id))
        for i, (a_start, a_end, a) in enumerate(members):
            if truncated:
                break
            for b_start, _b_end, b in members[i + 1:]:
                if b_start - a_end > window:
                    break  # sorted by start: later members start even further away
                try:
                    rel = tb.compare_intervals(
                        a.source_id, float(a.offset_sec), float(a.end_offset_sec or a.offset_sec),
                        b.source_id, float(b.offset_sec), float(b.end_offset_sec or b.offset_sec))
                except TypeError:
                    rel = None  # one anchor has a UTC offset, the other not: not comparable
                if rel is None:
                    continue  # not comparable: order unknown, never "not overlapping"
                order, seconds, basis = rel
                if order != "overlaps" and seconds > window:
                    continue
                pairs.append({
                    "relation": CO_OCCURRENCE_LABEL,
                    "item_a": a.item_id, "item_b": b.item_id,
                    "label_a": a.label, "label_b": b.label,
                    "source_a": a.source_id, "source_b": b.source_id,
                    "order": order,
                    "gap_sec": 0.0 if order == "overlaps" else round(seconds, 3),
                    "overlap_sec": round(seconds, 3) if order == "overlaps" else 0.0,
                    "basis": "same recording clock" if basis == SHARED_CLOCK else "both recordings anchored",
                    "clock_basis": basis,
                    "window_sec": window,
                })
                if len(pairs) >= max_pairs:
                    truncated = True
                    break
    return {"pairs": pairs, "window_sec": window, "truncated": truncated, "label": CO_OCCURRENCE_LABEL}
