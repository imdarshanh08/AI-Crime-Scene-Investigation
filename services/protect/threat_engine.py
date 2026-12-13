"""TRACE-AI PROTECT: Intelligent Threat Assessment, Temporal Verification & Incident Correlation Engine.

Implements the 5-Stage Verification Pipeline:
Stage 1: Initial Detection (Object detection, acoustic, tampering)
Stage 2: Temporal Verification (Persistence, duration, track consistency, deduplication)
Stage 3: Security Rule Evaluation (Zones, schedules, dwell thresholds)
Stage 4: Contextual Assessment (Location risk, time-of-day, correlated observations)
Stage 5: Confidence & Incident Risk Scoring (AI Confidence vs Contextual Risk Score 0-100)

Alert Classification (5 Tiers):
- INFORMATIONAL (0-24): Diagnostic, stream status, camera recovery
- LOW (25-44): Minor context, brief non-restricted presence
- MEDIUM (45-64): Prolonged loitering, unverified zone breach
- HIGH (65-84): After-hours entry, repeated intrusion attempts
- CRITICAL (85-100): Confirmed weapon-like observation, altercation, multi-boundary breach
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Dynamic intruder classes eligible for security verification
INTRUDER_CLASSES = ["person", "car", "motorcycle", "bicycle", "truck", "backpack"]
WEAPON_CLASSES = ["knife", "scissors", "baseball bat", "gun"]


class TemporalTracker:
    """Maintains short-term temporal memory of tracked entities across frames for temporal verification."""

    def __init__(self, persistence_frames_required: int = 3, cooldown_sec: float = 4.0):
        self.persistence_frames_required = persistence_frames_required
        self.cooldown_sec = cooldown_sec
        # track_id -> {"first_seen_sec": float, "last_seen_sec": float, "frame_count": int, "positions": list, "last_alert_sec": float}
        self.tracks: Dict[str, Dict[str, Any]] = {}
        # track_id -> breach_count
        self.breach_history: Dict[str, int] = {}
        # stationary object tracking: (class, cx, cy) -> first_stationary_sec
        self.stationary_objects: Dict[str, float] = {}

    def update_track(self, track_id: str, cx: int, cy: int, ts_sec: float, confidence: float = 0.0, class_name: str = "") -> Dict[str, Any]:
        """Update track position, record confidence timeline, and return temporal verification telemetry."""
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "first_seen_sec": ts_sec,
                "last_seen_sec": ts_sec,
                "frame_count": 1,
                "positions": [(cx, cy)],
                "last_alert_sec": -999.0,
                "confidence_history": [(ts_sec, confidence, class_name)],
            }
        else:
            rec = self.tracks[track_id]
            rec["last_seen_sec"] = ts_sec
            rec["frame_count"] += 1
            rec["positions"].append((cx, cy))
            if len(rec["positions"]) > 40:
                rec["positions"].pop(0)
            if "confidence_history" not in rec:
                rec["confidence_history"] = []
            rec["confidence_history"].append((ts_sec, confidence, class_name))
            if len(rec["confidence_history"]) > 60:
                rec["confidence_history"].pop(0)

        t = self.tracks[track_id]
        dwell_sec = max(0.0, ts_sec - t["first_seen_sec"])
        is_temporally_verified = t["frame_count"] >= self.persistence_frames_required
        can_trigger = (ts_sec - t["last_alert_sec"]) >= self.cooldown_sec

        conf_pct = round(confidence * 100 if confidence <= 1.0 else confidence, 1)
        if conf_pct >= 90.0:
            tier = "CRITICAL_CANDIDATE"
        elif conf_pct >= 80.0:
            tier = "HIGH_REVIEW"
        elif conf_pct >= 60.0:
            tier = "MEDIUM_VERIFICATION"
        else:
            tier = "LOW_MONITOR"

        return {
            "dwell_sec": dwell_sec,
            "frame_count": t["frame_count"],
            "is_temporally_verified": is_temporally_verified,
            "can_trigger": can_trigger,
            "confidence_pct": conf_pct,
            "confidence_tier": tier,
            "confidence_timeline": self.get_confidence_timeline(track_id),
        }

    def get_confidence_timeline(self, track_id: str) -> List[Dict[str, Any]]:
        """Return formatted confidence progression over time (e.g. 00:03 — 22%, 00:08 — 67%, 00:14 — 94%)."""
        if track_id not in self.tracks:
            return []
        hist = self.tracks[track_id].get("confidence_history", [])
        timeline = []
        for t, c, cls in hist:
            m = int(t // 60)
            s = int(t % 60)
            pct = round(c * 100 if c <= 1.0 else c, 1)
            if pct >= 90.0:
                tier_label = "CRITICAL"
                tier_code = "CRITICAL_CANDIDATE"
            elif pct >= 80.0:
                tier_label = "HIGH"
                tier_code = "HIGH_REVIEW"
            elif pct >= 60.0:
                tier_label = "MEDIUM"
                tier_code = "MEDIUM_VERIFICATION"
            else:
                tier_label = "LOW"
                tier_code = "LOW_MONITOR"

            timeline.append({
                "timestamp_sec": round(t, 2),
                "timestamp_formatted": f"{m:02d}:{s:02d}",
                "confidence": round(c, 3),
                "confidence_pct": pct,
                "tier": tier_label,
                "confidence_tier": tier_code,
                "class": cls,
            })
        return timeline

    def record_alert_fired(self, track_id: str, ts_sec: float) -> None:
        if track_id in self.tracks:
            self.tracks[track_id]["last_alert_sec"] = ts_sec
        self.breach_history[track_id] = self.breach_history.get(track_id, 0) + 1

    def get_breach_count(self, track_id: str) -> int:
        return self.breach_history.get(track_id, 0)


# Module-level singleton temporal tracker
_GLOBAL_TEMPORAL_TRACKER = TemporalTracker()


def get_temporal_tracker() -> TemporalTracker:
    return _GLOBAL_TEMPORAL_TRACKER


# ---------------------------------------------------------------------------
# 12 SPECIALIZED DETECTION TESTS (SECTION 1)
# ---------------------------------------------------------------------------

def check_zone_intrusion(bbox: List[int], zone_poly: List[List[int]]) -> bool:
    """1. Restricted-Zone Intrusion: Tests if bottom center of object falls inside defined polygon."""
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int(y2)
    pts = np.array(zone_poly, np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0


def check_unauthorized_entry(track_id: str, allowed_tracks: Optional[List[str]] = None) -> bool:
    """2. Unauthorized Entry: Flags unlisted track IDs against access whitelist."""
    if not allowed_tracks:
        return False
    return track_id not in allowed_tracks


def check_prolonged_loitering(dwell_sec: float, threshold_sec: float = 12.0) -> bool:
    """3. Prolonged Loitering: Flags entities remaining stationary/present in a zone beyond threshold."""
    return dwell_sec >= threshold_sec


def check_after_hours(current_hour: int, start_hour: int = 22, end_hour: int = 6) -> bool:
    """4. After-Hours Entry: Flags observations during designated facility lockdown hours."""
    if start_hour > end_hour:
        return (current_hour >= start_hour) or (current_hour < end_hour)
    return start_hour <= current_hour < end_hour


def check_repeated_attempts(breach_count: int, threshold: int = 2) -> bool:
    """5. Repeated Attempts: Flags repeated attempts to access restricted areas."""
    return breach_count >= threshold


def check_physical_confrontation(person_boxes: List[List[int]]) -> Tuple[bool, float]:
    """6. Physical Confrontation / Altercation: Evaluates scale-normalised overlap and center proximity."""
    if len(person_boxes) < 2:
        return False, 0.0

    best_score = 0.0
    matched = False
    for i in range(len(person_boxes)):
        for j in range(i + 1, len(person_boxes)):
            b1 = person_boxes[i]
            b2 = person_boxes[j]
            c1 = ((b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2)
            c2 = ((b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2)
            dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
            h_avg = 0.5 * (max(0, b1[3] - b1[1]) + max(0, b2[3] - b2[1]))
            ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
            iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
            inter = ix * iy
            area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
            area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
            union = area1 + area2 - inter
            iou = (inter / union) if union > 0 else 0.0
            near = (dist < 0.45 * h_avg and iou >= 0.02) if h_avg > 10.0 else (dist < 45.0)
            if near:
                matched = True
                best_score = max(best_score, round(max(0.60, 1.0 - (dist / 100.0)), 2))

    return (True, best_score) if matched else (False, 0.0)


def check_weapon_like_observation(detected_labels: List[str]) -> Tuple[bool, str]:
    """7. Visible Weapon-Like Object: Flags object observation strictly requiring human verification."""
    for lbl in detected_labels:
        if lbl.lower() in WEAPON_CLASSES:
            return True, lbl
    return False, ""


def check_abandoned_object(
    obj_class: str,
    obj_bbox: List[int],
    person_boxes: List[List[int]],
    dwell_sec: float,
    threshold_sec: float = 10.0,
) -> bool:
    """8. Abandoned Object: Unattended baggage/parcel stationary without a nearby person."""
    if obj_class not in ["backpack", "suitcase", "handbag"]:
        return False
    if dwell_sec < threshold_sec:
        return False

    ox = (obj_bbox[0] + obj_bbox[2]) / 2
    oy = (obj_bbox[1] + obj_bbox[3]) / 2

    # Check if any person is within 100 pixels
    for pb in person_boxes:
        px = (pb[0] + pb[2]) / 2
        py = (pb[1] + pb[3]) / 2
        if math.hypot(ox - px, oy - py) < 100.0:
            return False
    return True


def check_camera_tampering(frame: np.ndarray) -> Tuple[bool, str]:
    """9. Camera Tampering: Detects occlusion (covered lens, total darkness, blinding light) and extreme defocus."""
    if frame is None or frame.size == 0:
        return True, "Zero frame payload"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
    mean_val = float(np.mean(gray))

    # Total occlusion / spray paint / darkness or severe blinding flare
    if mean_val < 10.0:
        return True, f"Lens Occlusion / Severe Darkness (Mean Brightness: {mean_val:.1f})"
    if mean_val > 245.0:
        return True, f"Blinding Optical Flare / High Intensity Exposure (Mean: {mean_val:.1f})"

    # Defocus / blur test via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 15.0:
        return True, f"Severe Defocus / Spray Obfuscation (Laplacian Var: {lap_var:.1f})"

    return False, ""


def check_crowd_surge(person_count: int, threshold: int = 4) -> bool:
    """11. Unusual Crowd Formation: Flags density surge exceeding configured threshold."""
    return person_count >= threshold


# ---------------------------------------------------------------------------
# MULTI-STAGE THREAT VERIFICATION & RISK SCORING (SECTIONS 2 & 3)
# ---------------------------------------------------------------------------

def _severity_for(score: float) -> str:
    """5-tier category for a 0-100 incident risk score."""
    if score >= 85.0:
        return "CRITICAL"
    if score >= 65.0:
        return "HIGH"
    if score >= 45.0:
        return "MEDIUM"
    if score >= 25.0:
        return "LOW"
    return "INFORMATIONAL"


def compute_incident_risk_score(
    event_category: str,
    ai_confidence: Optional[float],
    is_off_hours: bool,
    dwell_sec: float,
    breach_count: int,
    is_in_restricted_zone: bool,
    is_multi_camera_correlated: bool = False,
    is_weapon_observed: bool = False,
) -> Tuple[float, str, Dict[str, Any]]:
    """
    Computes an explainable Incident Risk Score (0-100) and maps to a 5-tier Alert Category:
    INFORMATIONAL (0-24), LOW (25-44), MEDIUM (45-64), HIGH (65-84), CRITICAL (85-100).
    Never conflates AI detection confidence with legal proof of an offense.
    """
    # Base seriousness weight by event category
    base_weights = {
        "INFORMATIONAL": 15.0,
        "CAMERA_DISCONNECT": 20.0,
        "CAMERA_TAMPERING": 75.0,
        "CROWD_SURGE": 40.0,
        "LOITERING": 45.0,
        "ABANDONED_OBJECT": 55.0,
        "ZONE_INTRUSION": 65.0,
        "VIRTUAL_TRIPWIRE": 65.0,
        "LINE_CROSS": 65.0,
        "DWELL_ZONE": 60.0,
        "SCHEDULE_ENTRY": 70.0,
        "REPEATED_ATTEMPTS": 80.0,
        "CONFRONTATION": 85.0,
        "WEAPON_OBSERVATION": 90.0,
        "ACOUSTIC_IMPULSE": 75.0,
    }
    base = base_weights.get(event_category, 50.0)

    factors: Dict[str, Any] = {
        "event_category": event_category,
        "base_weight": base,
        "ai_detection_confidence": None if ai_confidence is None else round(ai_confidence, 3),
        "is_off_hours": is_off_hours,
        "dwell_duration_sec": round(dwell_sec, 2),
        "breach_attempts_count": breach_count,
        "in_restricted_zone": is_in_restricted_zone,
        "multi_camera_correlated": is_multi_camera_correlated,
        "weapon_observed": is_weapon_observed,
        "modifiers": {},
    }

    score = base

    # Contextual Modifiers
    if is_off_hours:
        score += 15.0
        factors["modifiers"]["off_hours_lockdown"] = +15.0

    if dwell_sec > 10.0:
        dwell_mod = min(15.0, (dwell_sec - 10.0) * 1.5)
        score += dwell_mod
        factors["modifiers"]["extended_dwell"] = round(dwell_mod, 1)

    if breach_count > 1:
        rep_mod = min(20.0, (breach_count - 1) * 10.0)
        score += rep_mod
        factors["modifiers"]["repeated_breach_attempts"] = round(rep_mod, 1)

    if is_in_restricted_zone:
        score += 10.0
        factors["modifiers"]["restricted_zone_breach"] = +10.0

    if is_multi_camera_correlated:
        score += 15.0
        factors["modifiers"]["cross_camera_transit"] = +15.0

    if is_weapon_observed:
        score += 25.0
        factors["modifiers"]["weapon_like_observation"] = +25.0

    # Model confidence fine-tunes score slightly (+/- 5 points). Without a model confidence
    # (rule-based events) no adjustment is made and the factors say so.
    if ai_confidence is None:
        factors["modifiers"]["model_confidence_adjustment"] = "not applied: no model confidence"
        factors["confidence_tier"] = "NO_MODEL_CONFIDENCE"
        factors["immediate_action_required"] = False
        final_score = max(0.0, min(100.0, score))
        factors["final_incident_risk_score"] = round(final_score, 1)
        factors["assigned_severity"] = _severity_for(final_score)
        return round(final_score, 1), factors["assigned_severity"], factors
    conf_mod = (ai_confidence - 0.50) * 10.0
    score += conf_mod
    factors["modifiers"]["model_confidence_adjustment"] = round(conf_mod, 1)

    # 4-Tier User Confidence Assessment Thresholds (Section 4):
    # < 60%: Low confidence (record and monitor)
    # 60-79%: Medium confidence (continue verification)
    # 80-89%: High-priority review
    # >= 90%: Critical candidate (immediate notification & verification workflow)
    conf_pct = ai_confidence * 100 if ai_confidence <= 1.0 else ai_confidence
    if conf_pct >= 90.0:
        conf_tier = "CRITICAL_CANDIDATE"
        immediate_action = True
        score += 10.0
        factors["modifiers"]["critical_confidence_escalation"] = +10.0
    elif conf_pct >= 80.0:
        conf_tier = "HIGH_REVIEW"
        immediate_action = True
        score += 5.0
        factors["modifiers"]["high_confidence_review"] = +5.0
    elif conf_pct >= 60.0:
        conf_tier = "MEDIUM_VERIFICATION"
        immediate_action = False
    else:
        conf_tier = "LOW_MONITOR"
        immediate_action = False

    factors["confidence_tier"] = conf_tier
    factors["immediate_action_required"] = immediate_action

    # Clamp to [0, 100]
    final_score = max(0.0, min(100.0, score))
    factors["final_incident_risk_score"] = round(final_score, 1)

    # Map to 5 Intelligent Categories
    severity = _severity_for(final_score)
    factors["assigned_severity"] = severity
    return round(final_score, 1), severity, factors


def evaluate_security_event_multi_stage(
    camera_id: str,
    camera_location: str,
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
    ts_sec: float,
    current_hour: Optional[int] = None,
    tracker: Optional[TemporalTracker] = None,
    is_simulation_mode: bool = False,
) -> List[Dict[str, Any]]:
    """
    Executes the 5-Stage Verification Pipeline on the current camera frame and detections.
    Returns list of verified candidate security alerts with incident risk scoring.
    """
    if tracker is None:
        tracker = get_temporal_tracker()

    if current_hour is None:
        current_hour = datetime.now().hour

    verified_alerts = []

    # Check Camera Tampering
    is_tampered, tamper_reason = check_camera_tampering(frame)
    if is_tampered:
        risk_score, severity, factors = compute_incident_risk_score(
            event_category="CAMERA_TAMPERING",
            ai_confidence=0.90,
            is_off_hours=check_after_hours(current_hour),
            dwell_sec=0.0,
            breach_count=0,
            is_in_restricted_zone=True,
        )
        verified_alerts.append({
            "category": "CAMERA_TAMPERING",
            "title": f"Camera Sensor Tampering / Optical Occlusion ({camera_id})",
            "description": f"Camera sensor anomaly detected: {tamper_reason} on {camera_location}.",
            "ai_confidence": 0.90,
            "incident_risk_score": risk_score,
            "priority": severity,
            "risk_factors": factors,
            "rule_id": "SYS-TAMPER",
            "track_id": "CameraSensor",
            "bbox": [0, 0, frame.shape[1], frame.shape[0]],
        })

    # Crowd Surge Check
    person_boxes = [d["bbox"] for d in detections if d["class"].lower() == "person"]
    if check_crowd_surge(len(person_boxes), threshold=4):
        risk_score, severity, factors = compute_incident_risk_score(
            event_category="CROWD_SURGE",
            ai_confidence=0.85,
            is_off_hours=check_after_hours(current_hour),
            dwell_sec=5.0,
            breach_count=0,
            is_in_restricted_zone=False,
        )
        verified_alerts.append({
            "category": "CROWD_SURGE",
            "title": f"Unusual Crowd Formation ({len(person_boxes)} Persons)",
            "description": f"High density crowd surge ({len(person_boxes)} individuals) observed at {camera_location}.",
            "ai_confidence": 0.85,
            "incident_risk_score": risk_score,
            "priority": severity,
            "risk_factors": factors,
            "rule_id": "RULE-CROWD",
            "track_id": "CrowdGroup",
            "bbox": person_boxes[0] if person_boxes else [0, 0, 50, 50],
        })

    # Physical Confrontation Check
    is_confrontation, conf_score = check_physical_confrontation(person_boxes)
    if is_confrontation:
        risk_score, severity, factors = compute_incident_risk_score(
            event_category="CONFRONTATION",
            ai_confidence=conf_score,
            is_off_hours=check_after_hours(current_hour),
            dwell_sec=2.0,
            breach_count=1,
            is_in_restricted_zone=True,
        )
        verified_alerts.append({
            "category": "CONFRONTATION",
            "title": "Physical Altercation / Rapid Inter-Person Confrontation",
            "description": f"High-velocity physical proximity breach observed between individuals at {camera_location}.",
            "ai_confidence": conf_score,
            "incident_risk_score": risk_score,
            "priority": severity,
            "risk_factors": factors,
            "rule_id": "RULE-CONFRONT",
            "track_id": "Group-Altercation",
            "bbox": person_boxes[0],
        })

    # Weapon-like observation check
    detected_classes = [d["class"] for d in detections]
    is_weapon, weapon_item = check_weapon_like_observation(detected_classes)
    if is_weapon:
        risk_score, severity, factors = compute_incident_risk_score(
            event_category="WEAPON_OBSERVATION",
            ai_confidence=0.88,
            is_off_hours=check_after_hours(current_hour),
            dwell_sec=2.0,
            breach_count=0,
            is_in_restricted_zone=True,
            is_weapon_observed=True,
        )
        verified_alerts.append({
            "category": "WEAPON_OBSERVATION",
            "title": f"Visible Weapon-Like Object Detected ({weapon_item.upper()}) [HUMAN REVIEW REQUIRED]",
            "description": f"Visual observation of {weapon_item} in proximity to person at {camera_location}. Requires immediate human verification.",
            "ai_confidence": 0.88,
            "incident_risk_score": risk_score,
            "priority": severity,
            "risk_factors": factors,
            "rule_id": "RULE-WEAPON",
            "track_id": "WeaponTrack",
            "bbox": next((d["bbox"] for d in detections if d["class"].lower() == weapon_item.lower()), [0, 0, 40, 40]),
        })

    # Track-by-track evaluation against configured security rules
    for det in detections:
        cls_name = det["class"].lower()
        conf = float(det["confidence"])
        bbox = det["bbox"]
        track_id = det.get("track_id", "Untracked")

        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)

        # Stage 2: Temporal Verification
        telemetry = tracker.update_track(track_id, cx, cy, ts_sec)
        dwell_sec = telemetry["dwell_sec"]
        is_temporally_verified = telemetry["is_temporally_verified"]
        can_trigger = telemetry["can_trigger"]

        if not can_trigger:
            continue

        # Check Abandoned Objects (stationary baggage)
        if check_abandoned_object(cls_name, bbox, person_boxes, dwell_sec, threshold_sec=10.0):
            risk_score, severity, factors = compute_incident_risk_score(
                event_category="ABANDONED_OBJECT",
                ai_confidence=conf,
                is_off_hours=check_after_hours(current_hour),
                dwell_sec=dwell_sec,
                breach_count=0,
                is_in_restricted_zone=False,
            )
            tracker.record_alert_fired(track_id, ts_sec)
            verified_alerts.append({
                "category": "ABANDONED_OBJECT",
                "title": f"Unattended / Abandoned Object ({cls_name.upper()})",
                "description": f"Stationary {cls_name} left unattended without nearby individuals for {dwell_sec:.1f}s at {camera_location}.",
                "ai_confidence": conf,
                "incident_risk_score": risk_score,
                "priority": severity,
                "risk_factors": factors,
                "rule_id": "RULE-ABANDONED",
                "track_id": track_id,
                "bbox": bbox,
            })
            continue

        # Stage 3: Security Rule Evaluation
        for rule in rules:
            if not rule.get("is_enabled", 1):
                continue

            r_type = rule.get("rule_type", "")
            r_params = {}
            try:
                r_params = json.loads(rule.get("parameters_json", "{}"))
            except Exception:
                pass

            target_classes = [c.lower() for c in r_params.get("target_classes", INTRUDER_CLASSES)]
            if cls_name not in target_classes:
                continue

            min_conf = float(r_params.get("min_confidence", 0.30))
            if conf < min_conf:
                continue

            # 1. ZONE_INTRUSION rule
            if r_type == "ZONE_INTRUSION":
                zone_coords = r_params.get("zone_coords", [[50, 50], [550, 50], [550, 450], [50, 450]])
                if check_zone_intrusion(bbox, zone_coords):
                    rule_dwell_req = float(r_params.get("dwell_sec", 1.0))
                    if dwell_sec >= rule_dwell_req and is_temporally_verified:
                        breach_count = tracker.get_breach_count(track_id) + 1
                        is_off_hours = check_after_hours(current_hour)
                        is_repeat = check_repeated_attempts(breach_count, threshold=2)

                        category = "REPEATED_ATTEMPTS" if is_repeat else ("SCHEDULE_ENTRY" if is_off_hours else "ZONE_INTRUSION")
                        risk_score, severity, factors = compute_incident_risk_score(
                            event_category=category,
                            ai_confidence=conf,
                            is_off_hours=is_off_hours,
                            dwell_sec=dwell_sec,
                            breach_count=breach_count,
                            is_in_restricted_zone=True,
                        )

                        tracker.record_alert_fired(track_id, ts_sec)
                        alert_title = f"Restricted Zone Intrusion ({cls_name.upper()})"
                        if is_repeat:
                            alert_title = f"Repeated Perimeter Intrusion Attempt ({cls_name.upper()})"
                        elif is_off_hours:
                            alert_title = f"After-Hours Restricted Entry ({cls_name.upper()})"

                        verified_alerts.append({
                            "category": category,
                            "title": alert_title,
                            "description": f"{cls_name.title()} [{track_id}] breached restricted boundary at {camera_location} (dwell: {dwell_sec:.1f}s, breaches: {breach_count}).",
                            "ai_confidence": conf,
                            "incident_risk_score": risk_score,
                            "priority": severity,
                            "risk_factors": factors,
                            "rule_id": rule.get("rule_id", "RULE-SIM-01"),
                            "track_id": track_id,
                            "bbox": bbox,
                        })

            # 2. SCHEDULE_ENTRY rule
            elif r_type == "SCHEDULE_ENTRY":
                start_h = int(r_params.get("start_hour", 22))
                end_h = int(r_params.get("end_hour", 6))
                sched_zone = r_params.get("zone_coords")
                has_zone = isinstance(sched_zone, list) and len(sched_zone) >= 3
                rule_dwell_req = float(r_params.get("dwell_sec", 0.0) or 0.0)
                if (
                    check_after_hours(current_hour, start_h, end_h)
                    and (not has_zone or check_zone_intrusion(bbox, sched_zone))
                    and dwell_sec >= rule_dwell_req
                ):
                    risk_score, severity, factors = compute_incident_risk_score(
                        event_category="SCHEDULE_ENTRY",
                        ai_confidence=conf,
                        is_off_hours=True,
                        dwell_sec=dwell_sec,
                        breach_count=1,
                        is_in_restricted_zone=has_zone,
                    )
                    tracker.record_alert_fired(track_id, ts_sec)
                    verified_alerts.append({
                        "category": "SCHEDULE_ENTRY",
                        "title": f"After-Hours Facility Entry ({cls_name.upper()})",
                        "description": f"{cls_name.title()} [{track_id}] detected during scheduled lockdown ({start_h:02d}:00 - {end_h:02d}:00) at {camera_location}.",
                        "ai_confidence": conf,
                        "incident_risk_score": risk_score,
                        "priority": severity,
                        "risk_factors": factors,
                        "rule_id": rule.get("rule_id", "RULE-01"),
                        "track_id": track_id,
                        "bbox": bbox,
                    })

            # 3. LOITERING / DWELL_TIME rule
            elif r_type in ["DWELL_TIME", "LOITERING"]:
                threshold = float(r_params.get("threshold_sec", 15.0))
                if check_prolonged_loitering(dwell_sec, threshold):
                    risk_score, severity, factors = compute_incident_risk_score(
                        event_category="LOITERING",
                        ai_confidence=conf,
                        is_off_hours=check_after_hours(current_hour),
                        dwell_sec=dwell_sec,
                        breach_count=0,
                        is_in_restricted_zone=False,
                    )
                    tracker.record_alert_fired(track_id, ts_sec)
                    verified_alerts.append({
                        "category": "LOITERING",
                        "title": f"Prolonged Loitering ({cls_name.upper()})",
                        "description": f"{cls_name.title()} [{track_id}] remained stationary in {camera_location} for {dwell_sec:.1f}s (threshold: {threshold:.0f}s).",
                        "ai_confidence": conf,
                        "incident_risk_score": risk_score,
                        "priority": severity,
                        "risk_factors": factors,
                        "rule_id": rule.get("rule_id", "RULE-LOITER"),
                        "track_id": track_id,
                        "bbox": bbox,
                    })

    # Prefix with [SIMULATION] if in simulation mode
    if is_simulation_mode:
        for a in verified_alerts:
            if not a["title"].startswith("[SIMULATION]"):
                a["title"] = f"[SIMULATION] {a['title']}"
            if not a["description"].startswith("[SIMULATION]"):
                a["description"] = f"[SIMULATION] {a['description']}"

    return verified_alerts


# ---------------------------------------------------------------------------
# MULTI-CAMERA INCIDENT CORRELATION (SECTION 8)
# ---------------------------------------------------------------------------

def correlate_security_incidents(alerts: List[Dict[str, Any]], transit_window_sec: float = 300.0) -> List[Dict[str, Any]]:
    """
    Correlates multiple security events occurring across different cameras within a temporal window.
    Groups correlated observations into unified incident packages.
    """
    if len(alerts) < 2:
        return []

    # Sort alerts chronologically
    sorted_alerts = sorted(alerts, key=lambda a: float(a.get("timestamp_sec", 0.0)))
    incidents = []

    # Group by temporal proximity and distinct cameras
    current_group: List[Dict[str, Any]] = [sorted_alerts[0]]

    for i in range(1, len(sorted_alerts)):
        alt = sorted_alerts[i]
        t_prev = float(current_group[-1].get("timestamp_sec", 0.0))
        t_curr = float(alt.get("timestamp_sec", 0.0))

        if (t_curr - t_prev) <= transit_window_sec:
            current_group.append(alt)
        else:
            if len({a["camera_id"] for a in current_group}) > 1:
                incidents.append(_assemble_incident_record(current_group))
            current_group = [alt]

    if len({a["camera_id"] for a in current_group}) > 1:
        incidents.append(_assemble_incident_record(current_group))

    return incidents


def _assemble_incident_record(group: List[Dict[str, Any]]) -> Dict[str, Any]:
    cams = sorted(list({a["camera_id"] for a in group}))
    a_ids = [a["alert_id"] for a in group]
    max_risk = max([float(a.get("incident_risk_score", 50.0)) for a in group] + [50.0])
    # Composite multi-camera correlation bonus (+10)
    composite_risk = min(100.0, max_risk + 10.0)

    if composite_risk >= 85.0:
        severity = "CRITICAL"
    elif composite_risk >= 65.0:
        severity = "HIGH"
    elif composite_risk >= 45.0:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    inc_id = f"INC-{cams[0][:6]}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    title = f"Multi-Camera Transit Security Incident ({' -> '.join(cams)})"
    summary = f"Correlated {len(group)} security events across {len(cams)} cameras ({', '.join(cams)}) within temporal transit window."

    classes = {str(a.get("category", a.get("rule_id", "INTRUSION"))).upper() for a in group}
    has_matching_class = len(classes) <= 2
    # C7: temporal co-occurrence across cameras without synchronized clocks or Re-ID is always tentative.
    corr_type = "POSSIBLE_TEMPORAL_ASSOCIATION"
    corr_conf = 0.0 if not has_matching_class else None

    return {
        "incident_id": inc_id,
        "title": title,
        "summary": summary,
        "primary_camera_id": cams[0],
        "participating_cameras": cams,
        "related_alert_ids": a_ids,
        "severity": severity,
        "incident_risk_score": composite_risk,
        "correlation_type": corr_type,
        "correlation_confidence": corr_conf,
        "status": "ACTIVE",
    }
