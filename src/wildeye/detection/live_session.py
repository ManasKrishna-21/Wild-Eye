"""Session-stateful live motion detection helper for /api/motion_frame.

Note: The in-memory session dictionary is intended for a single-user local
prototype only and is not a solution for multiple concurrent users.
"""

import time
from typing import Any

import numpy as np

from config import CONFIG
from src.wildeye.detection.classifier import classify_crop
from src.wildeye.detection.logger import log_detection
from src.wildeye.detection.motion import (
    create_motion_detector,
    crop_box,
    detect_motion,
    largest_box,
)


def evict_expired_sessions(
    sessions_dict: dict[str, dict[str, Any]],
    ttl_seconds: float | None = None,
    now: float | None = None,
) -> list[str]:
    """Remove sessions whose last_seen timestamp is older than ttl_seconds."""
    ttl = CONFIG.detection.live_session_ttl_seconds if ttl_seconds is None else ttl_seconds
    current_time = time.monotonic() if now is None else now
    expired = [
        sid
        for sid, entry in sessions_dict.items()
        if (current_time - entry["last_seen"]) > ttl
    ]
    for sid in expired:
        del sessions_dict[sid]
    return expired


def process_live_frame(
    session_id: str,
    frame: np.ndarray,
    sessions_dict: dict[str, dict[str, Any]],
    classifier: Any,
    class_names: list[str],
    now: float | None = None,
    ttl_seconds: float | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Run stateful MOG2 motion detection and classification for one live frame."""
    current_time = time.monotonic() if now is None else now
    evict_expired_sessions(sessions_dict, ttl_seconds=ttl_seconds, now=current_time)

    if session_id not in sessions_dict:
        sessions_dict[session_id] = {
            "subtractor": create_motion_detector(),
            "last_seen": current_time,
        }
    else:
        sessions_dict[session_id]["last_seen"] = current_time

    subtractor = sessions_dict[session_id]["subtractor"]
    boxes, _ = detect_motion(frame, subtractor)
    box = largest_box(boxes)

    if box is None:
        return {
            "motion_detected": False,
            "box": None,
            "species": None,
            "confidence": None,
            "logged": False,
            "is_alert": False,
        }

    crop = crop_box(frame, box)
    species, confidence = classify_crop(crop, classifier, class_names)

    threshold = (
        CONFIG.detection.confidence_threshold
        if confidence_threshold is None
        else float(confidence_threshold)
    )
    logged = False
    if confidence >= threshold:
        log_detection(species, confidence, "live_monitor")
        logged = True

    alert_set = {s.lower() for s in CONFIG.detection.alert_species}
    is_alert = bool(species.lower() in alert_set and confidence >= threshold)

    return {
        "motion_detected": True,
        "box": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
        "species": species,
        "confidence": round(float(confidence), 3),
        "logged": logged,
        "is_alert": is_alert,
    }
