"""Training-time data augmentation.

Every transform here is chosen for a specific, stated reason tied to how
this system is actually deployed -- not a generic "more augmentation is
better" default. Keras automatically disables these layers at inference
time (``training=False``), so they cost nothing once the model is shipped.
"""

from __future__ import annotations

import tensorflow as tf

from config import CONFIG


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Build the training-only augmentation stack.

    Returns:
        A ``tf.keras.Sequential`` of augmentation layers, meant to be
        the first layer(s) inside a larger functional model so it runs
        on-device, batched, and only during ``model.fit``.

    Rationale per transform:
        - ``RandomFlip('horizontal')``: animals have no canonical facing
          direction in a photo, so mirroring is a label-preserving
          transform that doubles effective pose diversity.
        - ``RandomRotation``: a camera (handheld or trail-mounted) is
          rarely perfectly level; the model should not be brittle to a
          few degrees of tilt.
        - ``RandomZoom``: real camera-trap subjects appear at varying
          distances from the lens.
        - ``RandomBrightness`` / ``RandomContrast``: this is the
          transform most directly tied to the project's own stated test
          plan -- "different lighting conditions" -- and matters more
          here than in a typical classification task, since the live
          pipeline must work at dawn, dusk and in direct sun alike.
    """
    cfg = CONFIG.data
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(cfg.rotation_factor),
            tf.keras.layers.RandomZoom(cfg.zoom_factor),
            tf.keras.layers.RandomBrightness(cfg.brightness_factor),
            tf.keras.layers.RandomContrast(cfg.contrast_factor),
        ],
        name="augmentation",
    )
