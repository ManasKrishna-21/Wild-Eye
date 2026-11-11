"""Unit tests for classify_crop, using a stubbed model so this runs without
the real trained weights (useful in CI, where training artifacts don't exist).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.wildeye.detection.classifier import classify_crop

CLASS_NAMES = ["cat", "dog", "fox"]


class _FixedOutputModel:
    """A minimal stand-in for a Keras model: returns a fixed softmax-like output
    regardless of input, so tests can assert on known values without loading
    any real weights.
    """

    def __init__(self, probabilities: list[float]):
        self._probabilities = np.array([probabilities], dtype=np.float32)

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.ndim == 4 and batch.shape[0] == 1, "classify_crop must pass a single-image batch"
        return self._probabilities


def _dummy_crop(height: int = 50, width: int = 60) -> np.ndarray:
    """A small synthetic BGR crop -- content doesn't matter, only shape/dtype."""
    rng = np.random.default_rng(seed=0)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def test_classify_crop_returns_top_species_and_confidence():
    model = _FixedOutputModel([0.1, 0.7, 0.2])  # "dog" is the top prediction
    species, confidence = classify_crop(_dummy_crop(), model, CLASS_NAMES)

    assert species == "dog"
    assert confidence == pytest.approx(0.7)


def test_classify_crop_confidence_in_valid_range():
    model = _FixedOutputModel([0.05, 0.05, 0.90])
    _, confidence = classify_crop(_dummy_crop(), model, CLASS_NAMES)
    assert 0.0 <= confidence <= 1.0


def test_classify_crop_species_is_always_a_known_class():
    model = _FixedOutputModel([0.9, 0.05, 0.05])
    species, _ = classify_crop(_dummy_crop(), model, CLASS_NAMES)
    assert species in CLASS_NAMES


def test_classify_crop_resizes_arbitrary_input_shapes():
    """classify_crop must handle crops of any size -- the resize step is what
    makes that possible, so exercise two very different input shapes.
    """
    model = _FixedOutputModel([0.33, 0.33, 0.34])
    for shape in [(20, 20), (500, 10), (1, 1)]:
        species, confidence = classify_crop(_dummy_crop(*shape), model, CLASS_NAMES)
        assert species in CLASS_NAMES
        assert 0.0 <= confidence <= 1.0
