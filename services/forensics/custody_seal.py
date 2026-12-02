"""Tamper evidence for the chain of custody without a schema change (DF-COC).

``chain_of_custody_events`` is an ordinary table. A *seal* makes later changes detectable:

  h0 = SHA-256("TRACE-AI custody chain v1|" + case_id)
  hi = SHA-256(h(i-1) + canonical JSON of event i), events in insertion order (SQLite rowid)

A seal stores the number of events covered and the final hash, plus the hash of the previous
seal. Seals are appended to ``<outputs>/custody_seals/<case>.jsonl`` (never rewritten) and
printed in PDF reports, so a copy exists outside the database. Verification recomputes every
seal: editing, deleting or reordering a sealed event changes the hash. Events appended after the
last seal (whatever timestamp they carry) are reported as not yet sealed, not as alterations.

Limits, stated wherever the result is shown: whoever can rewrite both the database and the seal
file can forge a consistent pair; only a copy kept elsewhere (an exported report) proves an older
state. Sealing does not sign anything and says nothing about who made an entry.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ALGORITHM = "sha256-chain-v1"
FIELDS = ("event_id", "case_id", "source_id", "actor", "action", "sha256_before", "sha256_after", "details", "timestamp")
LIMITATION = ("A seal detects later changes to sealed custody events. Someone able to rewrite both the database and "
              "the seal file could forge a consistent pair; keep exported reports, which print the seal, elsewhere.")


def _seal_file(case_id: str, output_dir: Optional[Path] = None) -> Path:
    from core import config

    return Path(output_dir or config.OUTPUT_DIR) / "custody_seals" / (re.sub(r"[^A-Za-z0-9._-]", "_", case_id) + ".jsonl")


def custody_events(case_id: str) -> List[Dict[str, Any]]:
    """The case's custody events in insertion order."""
    from storage import db_manager

    with db_manager.get_db_connection() as conn:
        rows = conn.execute(f"SELECT {', '.join(FIELDS)} FROM chain_of_custody_events WHERE case_id = ? "
                            "ORDER BY rowid", (case_id,)).fetchall()
    return [{k: r[k] for k in FIELDS} for r in rows]


def chain_hash(case_id: str, events: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256(f"TRACE-AI custody chain v1|{case_id}".encode("utf-8")).hexdigest()
    for ev in events:
        canonical = json.dumps({k: ev.get(k) for k in FIELDS}, sort_keys=True, ensure_ascii=False, default=str)
        h = hashlib.sha256((h + canonical).encode("utf-8")).hexdigest()
    return h


def read_seals(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = _seal_file(case_id, output_dir)
    if not path.is_file():
        return []
    seals = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            seals.append({"unreadable": True, "raw": line[:120]})
            continue
        if rec.get("case_id") == case_id:
            seals.append(rec)
    return seals


def seal_case(case_id: str, actor: str = "Self-declared Investigator", output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Append a seal covering every custody event of the case recorded so far."""
    from storage import db_manager

    if not case_id or db_manager.get_investigation(case_id) is None:
        raise ValueError("A seal belongs to an existing investigation; none is selected.")
    events = custody_events(case_id)
    previous = [s for s in read_seals(case_id, output_dir) if not s.get("unreadable")]
    record = {
        "seal_id": f"SEAL-{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
        "case_id": case_id, "algorithm": ALGORITHM, "event_count": len(events),
        "last_event_id": events[-1]["event_id"] if events else None,
        "chain_hash": chain_hash(case_id, events),
        "previous_seal_hash": hashlib.sha256(json.dumps(previous[-1], sort_keys=True).encode()).hexdigest()
        if previous else None,
        "sealed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sealed_by": f"{actor} (self-declared, not authenticated)",
    }
    path = _seal_file(case_id, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:            # append only: earlier seals are never rewritten
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    db_manager.log_investigator_action("Custody record sealed", "Investigation", case_id,
                                       f"{record['event_count']} custody event(s); chain hash {record['chain_hash'][:16]}...")
    return record


def verify_case(case_id: str, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Recompute every seal of the case: INTACT, ALTERED or NO_SEAL, with the details."""
    events = custody_events(case_id)
    seals = read_seals(case_id, output_dir)
    checked, previous = [], None
    for s in seals:
        if s.get("unreadable"):
            checked.append({"seal_id": None, "status": "UNREADABLE", "detail": "A seal line could not be read."})
            continue
        n = int(s.get("event_count") or 0)
        problems = []
        if n > len(events):
            problems.append(f"sealed {n} event(s), only {len(events)} exist now")
        elif chain_hash(case_id, events[:n]) != s.get("chain_hash"):
            problems.append("sealed events were changed, removed or reordered")
        expected_prev = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest() if previous else None
        if s.get("previous_seal_hash") != expected_prev:
            problems.append("the seal sequence was altered")
        checked.append({"seal_id": s.get("seal_id"), "sealed_at": s.get("sealed_at"), "event_count": n,
                        "chain_hash": s.get("chain_hash"), "status": "ALTERED" if problems else "OK",
                        "detail": "; ".join(problems)})
        previous = s
    good = [c for c in checked if c["status"] == "OK"]
    status = "NO_SEAL" if not checked else ("INTACT" if len(good) == len(checked) else "ALTERED")
    last_count = good[-1]["event_count"] if good and status == "INTACT" else 0
    return {"case_id": case_id, "status": status, "seals": checked, "events_now": len(events),
            "unsealed_events": len(events) - last_count if status == "INTACT" else None,
            "latest": checked[-1] if checked else None, "limitation": LIMITATION}
