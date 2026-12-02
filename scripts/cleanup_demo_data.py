"""Remove owner-approved demonstration and test-leftover records from a TRACE-AI data folder (2026-12-01).

Owner decisions (2026-12-01): archive the seeded case INV-2026-HQ-0941 ("OPERATION TRACE") and the four cases that
tests left in the live database; remove the PROTECT demo cameras CAM-LIVE-01..03 with their rules RULE-01..03; remove
every stored PROTECT alert (simulation and camera-health) with its notifications, acknowledgements, escalations,
evidence packages, review history and the simulation footage record. KEEP: FIND history, CAM-SIM-01 and its rule
(RECORDED mode), audit_logs, chain_of_custody_events and gatekeeper_decisions (audit records, no foreign keys),
camera_transitions and gt_appearances (configuration / evaluation ground truth), and every row that refers to sources
outside these cases (the pending "dangling references" decision). No file is moved or deleted.

    python scripts/cleanup_demo_data.py --root <project or data clone>             # dry run: counts only
    python scripts/cleanup_demo_data.py --root <...> --apply --backup-dir <dir>     # needs a verified backup

The script never imports storage.db_manager (that would run migrations). It reads and writes the SQLite files
directly, one transaction per database, and refuses to commit if PRAGMA foreign_key_check reports any violation.
A JSON record of every removed id is written next to the backup (or printed in a dry run), so the removal can be
reviewed and reversed from the backup.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

CASES = ["INV-2026-HQ-0941", "INV-TEST-F60999", "INV-AUDIT-LIVE-2026", "INV-REEX-427846", "INV-DOC-66DB5B"]
DEMO_CAMERAS = ["CAM-LIVE-01", "CAM-LIVE-02", "CAM-LIVE-03"]
DEMO_RULES = ["RULE-01", "RULE-02", "RULE-03"]
KEEP_TABLES = {"audit_logs", "chain_of_custody_events", "gatekeeper_decisions"}   # audit records stay


def _in(values):
    return ",".join("?" * len(values)) or "NULL"


def _ids(con, sql, params=()):
    return sorted({r[0] for r in con.execute(sql, params).fetchall() if r[0] is not None})


def plan_master(con):
    s = {"cases": _ids(con, f"SELECT investigation_id FROM investigations WHERE investigation_id IN ({_in(CASES)})", CASES)}
    s["sources"] = _ids(con, f"SELECT source_id FROM evidence_sources WHERE investigation_id IN ({_in(CASES)})", CASES)
    paths = _ids(con, f"SELECT file_path FROM evidence_sources WHERE source_id IN ({_in(s['sources'])})", s["sources"])
    S, C = s["sources"], s["cases"]
    s["observations"] = _ids(con, f"SELECT observation_id FROM observations WHERE source_id IN ({_in(S)}) "
                                  f"OR investigation_id IN ({_in(C)})", S + C)
    s["reconstructions"] = _ids(con, f"SELECT recon_id FROM hybrid_reconstructions WHERE investigation_id IN ({_in(C)})", C)
    s["hypotheses"] = _ids(con, f"SELECT hypothesis_id FROM hypotheses WHERE investigation_id IN ({_in(C)})", C)
    s["authenticity_reports"] = _ids(con, f"SELECT report_id FROM media_authenticity_reports WHERE source_id IN "
                                          f"({_in(S)}) OR investigation_id IN ({_in(C)})", S + C)
    sim_paths = _ids(con, "SELECT file_path FROM protect_sim_footage")
    s["examinations"] = _ids(
        con, f"SELECT exam_id FROM forensic_examinations WHERE (context = 'INVESTIGATE' AND (context_ref IN ({_in(S)}) "
             f"OR file_path IN ({_in(paths)}))) OR (context = 'PROTECT' AND file_path IN ({_in(sim_paths)}))",
        S + paths + sim_paths)
    s["alerts"] = _ids(con, "SELECT alert_id FROM protect_alerts")
    s["demo_cameras"] = _ids(con, f"SELECT camera_id FROM protect_cameras WHERE camera_id IN ({_in(DEMO_CAMERAS)})",
                             DEMO_CAMERAS)
    s["demo_rules"] = _ids(con, f"SELECT rule_id FROM protect_rules WHERE rule_id IN ({_in(DEMO_RULES)}) "
                                f"OR camera_id IN ({_in(DEMO_CAMERAS)})", DEMO_RULES + DEMO_CAMERAS)
    s["sim_footage"] = _ids(con, "SELECT sim_footage_id FROM protect_sim_footage")
    return s


def master_deletes(s):
    S, C, A = s["sources"], s["cases"], s["alerts"]
    q = []
    add = lambda table, where, params: q.append((table, where, list(params)))
    add("forensic_findings", f"exam_id IN ({_in(s['examinations'])})", s["examinations"])
    add("forensic_test_results", f"exam_id IN ({_in(s['examinations'])})", s["examinations"])
    add("forensic_examinations", f"exam_id IN ({_in(s['examinations'])})", s["examinations"])
    add("media_authenticity_anomalies", f"report_id IN ({_in(s['authenticity_reports'])})", s["authenticity_reports"])
    add("media_authenticity_reports", f"report_id IN ({_in(s['authenticity_reports'])})", s["authenticity_reports"])
    add("observation_reviews", f"observation_id IN ({_in(s['observations'])})", s["observations"])
    add("observations", f"observation_id IN ({_in(s['observations'])})", s["observations"])
    add("hypothesis_evidence", f"hypothesis_id IN ({_in(s['hypotheses'])})", s["hypotheses"])
    add("hypotheses", f"hypothesis_id IN ({_in(s['hypotheses'])})", s["hypotheses"])
    add("hybrid_events", f"recon_id IN ({_in(s['reconstructions'])})", s["reconstructions"])
    add("hybrid_reconstructions", f"recon_id IN ({_in(s['reconstructions'])})", s["reconstructions"])
    for t in ("acoustic_events", "document_artifacts", "enhanced_media", "camera_coverage_gaps"):
        add(t, f"source_id IN ({_in(S)}) OR investigation_id IN ({_in(C)})", S + C)
    add("evidence_lifecycle", f"source_id IN ({_in(S)}) OR case_id IN ({_in(C)})", S + C)
    for t in ("track_embeddings", "gt_track_labels", "track_points", "trajectory_runs", "processing_jobs"):
        add(t, f"source_id IN ({_in(S)})", S)
    add("track_associations", f"source_a IN ({_in(S)}) OR source_b IN ({_in(S)})", S + S)
    add("evidence_sources", f"source_id IN ({_in(S)})", S)
    add("investigations", f"investigation_id IN ({_in(C)})", C)
    for t in ("protect_acknowledgements", "protect_notifications", "protect_review_history", "protect_escalations",
              "protect_evidence"):   # protect_incidents has no alert_id column (and is empty)
        add(t, f"alert_id IN ({_in(A)})", A)
    for t in ("protect_escalations", "protect_evidence"):
        add(t, f"camera_id IN ({_in(s['demo_cameras'])})", s["demo_cameras"])
    add("protect_alerts", f"alert_id IN ({_in(A)})", A)
    add("protect_rules", f"rule_id IN ({_in(s['demo_rules'])})", s["demo_rules"])
    add("protect_cameras", f"camera_id IN ({_in(s['demo_cameras'])})", s["demo_cameras"])
    add("protect_sim_footage", f"sim_footage_id IN ({_in(s['sim_footage'])})", s["sim_footage"])
    assert not {t for t, _, _ in q} & KEEP_TABLES
    return q


def aux_deletes(con_events, con_cross, con_graph, s):
    S, O = s["sources"], s["observations"]
    ev = (_ids(con_events, f"SELECT event_id FROM reconstructed_events WHERE source_id IN ({_in(S)})", S)
          if "reconstructed_events" in _tables(con_events) else [])
    s["reconstructed_events"] = ev
    return {
        "events": [("event_observations", f"event_id IN ({_in(ev)}) OR observation_id IN ({_in(O)})", ev + O),
                   ("event_review_history", f"event_id IN ({_in(ev)})", ev),
                   ("reconstructed_events", f"event_id IN ({_in(ev)})", ev)],
        "cross": [("camera_time_anchors", f"source_id IN ({_in(S)})", S)],
        "graph": [("graph_relationships", f"source_observation IN ({_in(O)}) OR target_observation IN ({_in(O)})", O + O)],
    }


def _tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def run(con, deletes, apply):
    counts, have = {}, _tables(con)
    if apply:
        con.execute("BEGIN IMMEDIATE")
    for table, where, params in deletes:
        if table not in have:
            continue
        n = con.execute(f'SELECT COUNT(*) FROM "{table}" WHERE {where}', params).fetchone()[0]
        if apply and n:
            con.execute(f'DELETE FROM "{table}" WHERE {where}', params)
        counts[table] = counts.get(table, 0) + n
    if apply:
        bad = con.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            con.execute("ROLLBACK")
            raise SystemExit(f"foreign-key violations after cleanup, rolled back: {bad[:5]}")
        return counts
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup-dir", help="existing folder holding the verified pre-cleanup database backup")
    a = ap.parse_args(argv)
    root = Path(a.root)
    dbs = {"master": root / "database" / "investigation_master.db", "events": root / "outputs" / "event_reconstruction.db",
           "cross": root / "outputs" / "cross_camera_links.db", "graph": root / "outputs" / "evidence_graph_relationships.db"}
    for p in dbs.values():
        if not p.is_file():
            raise SystemExit(f"missing database {p}")
    if a.apply and not (a.backup_dir and Path(a.backup_dir).is_dir()):
        raise SystemExit("--apply needs --backup-dir pointing at an existing backup folder")
    cons = {k: sqlite3.connect(str(p), isolation_level=None) for k, p in dbs.items()}
    for c in cons.values():
        c.execute("PRAGMA foreign_keys = OFF")   # deletion order handles children; checked before commit
    s = plan_master(cons["master"])
    plan = {"master": master_deletes(s), **aux_deletes(cons["events"], cons["cross"], cons["graph"], s)}
    if len(s["cases"]) != len(CASES):
        print(f"note: {len(CASES) - len(s['cases'])} target case(s) not present in this database")
    result = {"applied": a.apply, "at": datetime.now().isoformat(timespec="seconds"), "root": str(root),
              "ids": s, "deleted" if a.apply else "would_delete": {}}
    key = "deleted" if a.apply else "would_delete"
    for name, deletes in plan.items():
        result[key][name] = run(cons[name], deletes, a.apply)
        if a.apply:
            cons[name].execute("COMMIT")
    if a.apply:
        summary = "; ".join(f"{db}: " + ", ".join(f"{t}={n}" for t, n in c.items() if n) for db, c in result[key].items())
        cons["master"].execute(
            "INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp) VALUES (?, ?, ?, ?, ?)",
            ("DEMO_DATA_CLEANUP", "System", "cleanup_demo_data.py",
             f"Owner-approved demo/test-record cleanup (2026-12-01). Backup: {a.backup_dir}. {summary}"[:4000],
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        for name, c in cons.items():
            result.setdefault("fk_violations_after", {})[name] = len(c.execute("PRAGMA foreign_key_check").fetchall())
            result.setdefault("integrity_after", {})[name] = c.execute("PRAGMA integrity_check").fetchone()[0]
        out = Path(a.backup_dir) / "cleanup_record.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"record written to {out}")
    for c in cons.values():
        c.close()
    print(json.dumps({k: v for k, v in result.items() if k != "ids"}, indent=1))
    print("id counts:", {k: len(v) for k, v in s.items()})
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
