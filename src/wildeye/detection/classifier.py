"""Loading the shipped classifier and running it on a cropped image region."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from config import CONFIG

logger = logging.getLogger(__name__)


class ClassifierLoadError(RuntimeError):
    """Raised when the shipped model or its class names cannot be loaded."""


def load_classifier(
    model_path: Path | None = None, class_names_path: Path | None = None
) -> tuple[tf.keras.Model, list[str]]:
    """Load the shipped Keras classifier and its class-name index.

    Intended to be called exactly once, at application startup -- never
    per-request, since reloading a Keras model on every HTTP request would
    make each request take seconds instead of milliseconds.

    Args:
        model_path: Path to the ``.keras`` model file. Defaults to
            ``config.CONFIG.paths.shipped_model``.
        class_names_path: Path to the class-names JSON file. Defaults to
            ``config.CONFIG.paths.class_names_json``.

    Returns:
        A tuple ``(model, class_names)`` where ``class_names[i]`` is the
        species name for output index ``i``.

    Raises:
        ClassifierLoadError: If either file is missing -- with a message
            pointing at the training entry point that produces them,
            rather than a bare ``FileNotFoundError``.
    """
    model_path = model_path or CONFIG.paths.shipped_model
    class_names_path = class_names_path or CONFIG.paths.class_names_json

    if not model_path.exists() or not class_names_path.exists():
        raise ClassifierLoadError(
            f"Trained model not found at {model_path} (or class names at "
            f"{class_names_path}). Run `python -m src.wildeye.models.train` "
            "first to train and ship a model."
        )

    # Importing architectures registers the custom preprocessing layers
    # the saved model's Lambda layer refers to -- without this, load_model
    # raises "Could not locate function" in a fresh process (see
    # src.wildeye.models.architectures for why). Imported here, not at
    # module scope, purely to keep that dependency visible at the one call
    # site that doesn't already pull it in transitively.
    import src.wildeye.models.architectures  # noqa: F401

    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
    logger.info("Loaded classifier from %s (%d classes)", model_path, len(class_names))
    return model, class_names


def classify_crop(
    crop_bgr: np.ndarray,
    model: tf.keras.Model,
    class_names: list[str],
    img_size: tuple[int, int] | None = None,
) -> tuple[str, float]:
    """Classify one cropped image region.

    Args:
        crop_bgr: A BGR image array (OpenCV's native channel order), any
            size -- resized internally to the model's expected input.
        model: A loaded classifier, as returned by :func:`load_classifier`.
        class_names: Ordered class names matching the model's output index.
        img_size: Target spatial size. Defaults to
            ``config.CONFIG.data.img_size``.

    Returns:
        A tuple ``(species_name, confidence)`` where ``confidence`` is the
        model's own softmax probability for its top prediction, in
        ``[0, 1]``.
    """
    img_size = img_size or CONFIG.data.img_size

    resized = cv2.resize(crop_bgr, img_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    # Note: no manual preprocess_input call here -- it is baked into the
    # model's own graph (see src.wildeye.models.architectures), so applying
    # it again here would double-process the pixels and silently corrupt
    # predictions.
    batch = np.expand_dims(rgb, axis=0).astype(np.float32)

    predictions = model.predict(batch, verbose=0)
    predicted_idx = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_idx])
    species = class_names[predicted_idx]

    return species, confidence
