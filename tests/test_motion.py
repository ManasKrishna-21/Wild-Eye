"""Unit tests for motion detection, independent of the trained classifier."""

from __future__ import annotations

import numpy as np

from src.wildeye.detection.motion import create_motion_detector, crop_box, detect_motion, largest_box

FRAME_SIZE = (240, 320)  # (height, width)


def _static_frame() -> np.ndarray:
    """A flat gray frame with no motion content."""
    frame = np.full((*FRAME_SIZE, 3), 100, dtype=np.uint8)
    return frame


def _frame_with_moving_block(x: int, y: int, w: int, h: int) -> np.ndarray:
    """The same background with a bright rectangular block injected."""
    frame = _static_frame()
    frame[y : y + h, x : x + w] = 230
    return frame


def test_no_motion_on_identical_frames():
    """A background subtractor fed only identical static frames reports no motion."""
    bg_subtractor = create_motion_detector()
    boxes = []
    for _ in range(15):
        boxes, _ = detect_motion(_static_frame(), bg_subtractor)
    assert boxes == []


def test_detects_injected_moving_block():
    """Warm up on static frames, then inject a moving block and expect a detection
    whose bounding area roughly matches the injected block.
    """
    bg_subtractor = create_motion_detector()

    # Warm-up: let MOG2 learn the static background first.
    for _ in range(20):
        detect_motion(_static_frame(), bg_subtractor)

    block_x, block_y, block_w, block_h = 100, 80, 60, 50
    moving_frame = _frame_with_moving_block(block_x, block_y, block_w, block_h)

    boxes, mask = detect_motion(moving_frame, bg_subtractor, min_area=200)

    assert len(boxes) >= 1, "expected at least one motion region to be detected"
    box = largest_box(boxes)
    assert box is not None

    x, y, w, h = box
    detected_area = w * h
    injected_area = block_w * block_h
    # Allow generous tolerance -- morphological open/dilate changes the exact
    # box size, but it should be the same order of magnitude as the injected block.
    assert 0.3 * injected_area <= detected_area <= 3.0 * injected_area


def test_small_noise_is_filtered_by_min_area():
    """A tiny injected region below min_area should not be reported as motion."""
    bg_subtractor = create_motion_detector()
    for _ in range(20):
        detect_motion(_static_frame(), bg_subtractor)

    tiny_frame = _frame_with_moving_block(10, 10, 3, 3)  # 9px^2, far below any reasonable min_area
    boxes, _ = detect_motion(tiny_frame, bg_subtractor, min_area=500)
    assert boxes == []


def test_largest_box_picks_biggest_area():
    boxes = [(0, 0, 10, 10), (0, 0, 5, 5), (0, 0, 20, 5)]
    assert largest_box(boxes) == (0, 0, 10, 10)


def test_largest_box_empty_list_returns_none():
    assert largest_box([]) is None


def test_crop_box_extracts_correct_region():
    frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    crop = crop_box(frame, (10, 20, 30, 40))
    assert crop.shape == (40, 30, 3)
    np.testing.assert_array_equal(crop, frame[20:60, 10:40])
