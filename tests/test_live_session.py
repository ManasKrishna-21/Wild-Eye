"""Tests for stateful live motion-detection session logic."""

import numpy as np

from config import CONFIG
from src.wildeye.detection import live_session


class _FixedOutputModel:
    """Minimal stand-in for a Keras model returning fixed probabilities."""

    def __init__(self, probabilities: list[float]):
        self._probabilities = np.array([probabilities], dtype=np.float32)

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.ndim == 4 and batch.shape[0] == 1
        return self._probabilities


CLASS_NAMES = ["cat", "dog", "fox"]


def test_new_session_creates_fresh_subtractor():
    sessions: dict = {}
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    model = _FixedOutputModel([0.1, 0.8, 0.1])

    live_session.process_live_frame("sess-1", frame, sessions, model, CLASS_NAMES, now=10.0)

    assert "sess-1" in sessions
    assert "subtractor" in sessions["sess-1"]
    assert sessions["sess-1"]["last_seen"] == 10.0


def test_static_frame_returns_no_motion():
    sessions: dict = {}
    static_frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    model = _FixedOutputModel([0.1, 0.8, 0.1])

    # Warm up background model with identical static frames
    for t in range(3):
        result = live_session.process_live_frame(
            "sess-static", static_frame, sessions, model, CLASS_NAMES, now=float(t)
        )

    assert result["motion_detected"] is False
    assert result["box"] is None
    assert result["species"] is None
    assert result["confidence"] is None
    assert result["logged"] is False


def test_moving_block_returns_box_and_classification(monkeypatch):
    logged_calls = []
    monkeypatch.setattr(
        live_session,
        "log_detection",
        lambda species, conf, source: logged_calls.append((species, conf, source)),
    )

    sessions: dict = {}
    bg_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    model = _FixedOutputModel([0.1, 0.85, 0.05])

    # Establish background
    for t in range(3):
        live_session.process_live_frame(
            "sess-move", bg_frame, sessions, model, CLASS_NAMES, now=float(t)
        )

    # Inject a large bright moving block (> motion_min_area)
    logged_calls.clear()
    moving_frame = bg_frame.copy()
    moving_frame[50:150, 80:180] = 255

    result = live_session.process_live_frame(
        "sess-move", moving_frame, sessions, model, CLASS_NAMES, now=5.0
    )

    assert result["motion_detected"] is True
    assert result["box"] is not None
    assert len(result["box"]) == 4
    assert result["species"] == "dog"
    assert result["confidence"] >= CONFIG.detection.confidence_threshold
    assert result["logged"] is True
    assert len(logged_calls) == 1
    assert logged_calls[0][0] == "dog"
    assert round(logged_calls[0][1], 3) == result["confidence"]
    assert logged_calls[0][2] == "live_monitor"


def test_idle_session_evicted_past_ttl():
    sessions: dict = {}
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    model = _FixedOutputModel([0.1, 0.8, 0.1])

    live_session.process_live_frame("sess-old", frame, sessions, model, CLASS_NAMES, now=0.0)
    assert "sess-old" in sessions

    ttl = CONFIG.detection.live_session_ttl_seconds
    live_session.process_live_frame(
        "sess-new", frame, sessions, model, CLASS_NAMES, now=float(ttl) + 1.0
    )

    assert "sess-old" not in sessions
    assert "sess-new" in sessions


def test_dog_alert_and_confidence_threshold_override(monkeypatch):
    monkeypatch.setattr(live_session, "log_detection", lambda *args, **kwargs: None)

    sessions: dict = {}
    bg_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    moving_frame = bg_frame.copy()
    moving_frame[50:150, 80:180] = 255

    # Dog at 0.85 clears default threshold -> is_alert True
    dog_model = _FixedOutputModel([0.1, 0.85, 0.05])
    for t in range(3):
        live_session.process_live_frame("sess-alert", bg_frame, sessions, dog_model, CLASS_NAMES, now=float(t))
    res_dog = live_session.process_live_frame(
        "sess-alert", moving_frame, sessions, dog_model, CLASS_NAMES, now=5.0
    )
    assert res_dog["is_alert"] is True

    # Dog at 0.85 with per-request override 0.90 -> is_alert False and logged False
    res_high_thresh = live_session.process_live_frame(
        "sess-alert",
        moving_frame,
        sessions,
        dog_model,
        CLASS_NAMES,
        now=6.0,
        confidence_threshold=0.90,
    )
    assert res_high_thresh["is_alert"] is False
    assert res_high_thresh["logged"] is False

    # Cat at 0.85 -> is_alert False
    cat_model = _FixedOutputModel([0.85, 0.1, 0.05])
    res_cat = live_session.process_live_frame(
        "sess-alert", moving_frame, sessions, cat_model, CLASS_NAMES, now=7.0
    )
    assert res_cat["is_alert"] is False
