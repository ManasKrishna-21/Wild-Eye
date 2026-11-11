"""Model architectures: MobileNetV2 baseline and EfficientNetB0 comparison.

Both builders share one head-construction function and an identical
transfer-learning shape (augmentation -> preprocessing -> frozen base ->
pooling -> dropout -> dense). The *only* difference between the two models
this project trains is the base network itself -- that discipline is what
makes the Section 5 architecture comparison a genuinely controlled
experiment rather than two differently-tuned pipelines being compared
unfairly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import tensorflow as tf

from config import CONFIG
from src.wildeye.data.augment import build_augmentation_pipeline


@dataclass(frozen=True)
class BuiltModel:
    """A model plus a handle on its frozen base, for later fine-tuning."""

    model: tf.keras.Model
    base_model: tf.keras.Model
    name: str


# --- Registered preprocessing wrappers -------------------------------------
#
# These exist ONLY because of a Keras 3 serialization gap: a Lambda layer
# wrapping a bare `tf.keras.applications.*.preprocess_input` reference
# saves fine, but `tf.keras.models.load_model()` cannot resolve it back in
# a *fresh process* ("Could not locate function 'preprocess_input'") --
# training and serving almost always happen in separate processes here
# (train.py now, app.py or export_tflite.py later), so this isn't an edge
# case, it's the normal path. `@register_keras_serializable` fixes it: as
# long as this module has been imported at least once in the current
# process (every load_model() call site in this project imports it,
# directly or transitively via train.py), Keras can look the function back
# up by its registered name. Each architecture gets its own distinct name
# -- both frameworks' real `preprocess_input` functions share the bare
# name "preprocess_input", which would collide if reused here.
@tf.keras.utils.register_keras_serializable(package="wildeye", name="mobilenetv2_preprocess")
def _mobilenetv2_preprocess(x: tf.Tensor) -> tf.Tensor:
    """Registered, loadable wrapper around MobileNetV2's preprocess_input."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(x)


@tf.keras.utils.register_keras_serializable(package="wildeye", name="efficientnetb0_preprocess")
def _efficientnetb0_preprocess(x: tf.Tensor) -> tf.Tensor:
    """Registered, loadable wrapper around EfficientNetB0's preprocess_input."""
    return tf.keras.applications.efficientnet.preprocess_input(x)


def _build_from_base(
    base_constructor: Callable[..., tf.keras.Model],
    preprocess_fn: Callable[[tf.Tensor], tf.Tensor],
    num_classes: int,
    name: str,
) -> BuiltModel:
    """Shared construction path for any ImageNet-pretrained base model.

    Args:
        base_constructor: e.g. ``tf.keras.applications.MobileNetV2``.
        preprocess_fn: The matching ``preprocess_input`` for that base --
            using the wrong one silently degrades accuracy, since each
            ImageNet backbone was trained on a specific pixel-scaling
            convention.
        num_classes: Number of output species.
        name: Model name, used for the Keras model and for logging.

    Returns:
        A ``BuiltModel`` wrapping the compiled-later functional model.
    """
    img_size = CONFIG.data.img_size
    base_model = base_constructor(
        input_shape=img_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Stage 1: frozen base, train head only.

    inputs = tf.keras.Input(shape=img_size + (3,), name="image")
    x = build_augmentation_pipeline()(inputs)
    # Wrapped in an explicit, named Lambda layer (rather than calling
    # preprocess_fn directly on the KerasTensor) so this step shows up as a
    # real entry in model.layers -- src.wildeye.evaluation.gradcam depends
    # on every transformation being a traversable layer, with none inlined
    # as an untracked op.
    x = tf.keras.layers.Lambda(preprocess_fn, name="preprocess_input")(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="pooled_features")(x)
    x = tf.keras.layers.Dropout(CONFIG.train.dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=name)
    return BuiltModel(model=model, base_model=base_model, name=name)


def build_mobilenetv2(num_classes: int) -> BuiltModel:
    """Build the MobileNetV2 baseline -- optimized for edge/mobile inference.

    Args:
        num_classes: Number of species to classify.

    Returns:
        A ``BuiltModel`` ready for Stage 1 compilation and training.
    """
    return _build_from_base(
        tf.keras.applications.MobileNetV2,
        _mobilenetv2_preprocess,
        num_classes,
        name="mobilenetv2",
    )


def build_efficientnetb0(num_classes: int) -> BuiltModel:
    """Build the EfficientNetB0 comparison architecture.

    EfficientNetB0 typically trades a larger parameter count and slower
    inference for higher accuracy than MobileNetV2. Training it under the
    identical protocol as the baseline is what makes that tradeoff
    measurable (see ``experiments/results.json`` after running
    ``train.py``) rather than assumed.

    Args:
        num_classes: Number of species to classify.

    Returns:
        A ``BuiltModel`` ready for Stage 1 compilation and training.
    """
    return _build_from_base(
        tf.keras.applications.EfficientNetB0,
        _efficientnetb0_preprocess,
        num_classes,
        name="efficientnetb0",
    )


ARCHITECTURE_REGISTRY: dict[str, Callable[[int], BuiltModel]] = {
    "mobilenetv2": build_mobilenetv2,
    "efficientnetb0": build_efficientnetb0,
}
