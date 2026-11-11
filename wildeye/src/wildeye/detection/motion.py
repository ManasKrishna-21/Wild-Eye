"""Motion detection via background subtraction.

Isolated as its own pure-logic module, independent of the classifier and
of Flask, specifically so it can be unit-tested with a synthetic frame pair
(see ``tests/test_motion.py``) rather than only exercised manually through
the running app.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from config import CONFIG

logger = logging.getLogger(__name__)

BoundingBox = tuple[int, int, int, int]  # (x, y, w, h)


def create_motion_detector() -> cv2.BackgroundSubtractorMOG2:
    """Create a fresh MOG2 background subtractor.

    A new instance is required per video source (it learns that source's
    background over time) -- never share one across unrelated clips.

    Returns:
        A configured ``cv2.BackgroundSubtractorMOG2``.
    """
    cfg = CONFIG.detection
    return cv2.createBackgroundSubtractorMOG2(
        history=cfg.mog2_history, varThreshold=cfg.mog2_var_threshold, detectShadows=True
    )


def detect_motion(
    frame: np.ndarray,
    bg_subtractor: cv2.BackgroundSubtractorMOG2,
    min_area: int | None = None,
) -> tuple[list[BoundingBox], np.ndarray]:
    """Detect moving regions in one frame against the subtractor's learned background.

    Args:
        frame: A BGR frame, as read by ``cv2.VideoCapture``.
        bg_subtractor: A detector created by :func:`create_motion_detector`,
            already fed prior frames from the same source.
        min_area: Minimum contour area (pixels) to count as motion, filtering
            out sensor noise and small lighting flicker. Defaults to
            ``config.CONFIG.detection.motion_min_area``.

    Returns:
        A tuple of (bounding boxes of motion regions, the cleaned binary
        foreground mask) -- the mask is returned mainly for debugging/
        visualization, not required by the caller.
    """
    min_area = min_area if min_area is not None else CONFIG.detection.motion_min_area

    fg_mask = bg_subtractor.apply(frame)
    # Shadows are marked gray (127) by MOG2 with detectShadows=True; a hard
    # threshold at 200 keeps only solid white (255) foreground, discarding
    # shadow pixels without a separate shadow-removal step.
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)  # remove small noise speckles
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)  # reconnect a fragmented blob

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[BoundingBox] = []
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            boxes.append(cv2.boundingRect(contour))

    return boxes, fg_mask


def largest_box(boxes: list[BoundingBox]) -> BoundingBox | None:
    """Return the largest-area box from a list, or ``None`` if the list is empty.

    Used when several motion regions appear in one frame -- the largest is
    taken as the most likely real subject rather than a smaller noise
    artifact.
    """
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_box(frame: np.ndarray, box: BoundingBox) -> np.ndarray:
    """Crop a bounding box region out of a frame.

    Args:
        frame: The source frame (BGR or RGB, any channel order).
        box: An ``(x, y, w, h)`` bounding box, as returned by
            :func:`detect_motion`.

    Returns:
        The cropped sub-array. May be empty (``size == 0``) if the box is
        degenerate -- callers should check ``crop.size > 0`` before use.
    """
    x, y, w, h = box
    return frame[y : y + h, x : x + w]
