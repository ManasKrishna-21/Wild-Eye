"""Grad-CAM: visual explanations for why the classifier predicted what it did.

Implemented directly against ``tf.GradientTape`` and the model's own final
convolutional feature map -- not a call into a third-party explainability
library. The point of this module in the project is to demonstrate that the
mechanism is understood, not merely invoked: Grad-CAM works by taking the
gradient of the predicted class's score with respect to the last
convolutional layer's activations, using those gradients to weight each
feature-map channel by "how much it mattered for this prediction," and
summing the weighted channels into a single heatmap.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization" (2017).

Architectural note: every model this project builds (see
``src.wildeye.models.architectures``) has the shape
``Input -> augmentation -> preprocess_input -> base_model -> GlobalAveragePooling2D
-> Dropout -> Dense``. ``base_model``'s own output *is* the last convolutional
feature map (that is exactly why ``GlobalAveragePooling2D`` is applied
immediately after it) -- so this module targets that output directly rather
than searching for an internal layer name inside the backbone, which would
be fragile across MobileNetV2 vs. EfficientNetB0 and across TensorFlow
versions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard requirement at runtime
    cv2 = None

from config import CONFIG

logger = logging.getLogger(__name__)


class GradCAMError(RuntimeError):
    """Raised when a model has no identifiable convolutional backbone to explain from."""


def _get_base_submodel(model: tf.keras.Model) -> tf.keras.Model:
    """Return the nested ImageNet backbone inside the full classifier.

    The functional model built by ``architectures.py`` contains two nested
    ``tf.keras.Model`` instances: the augmentation ``Sequential`` (zero
    weights) and the ImageNet backbone (millions of weights). We pick the
    one with the most parameters rather than matching on name, since the
    backbone's default Keras name differs between MobileNetV2 and
    EfficientNetB0 and across TensorFlow versions.

    Args:
        model: A trained classifier built by
            ``src.wildeye.models.architectures``.

    Returns:
        The backbone sub-model.

    Raises:
        GradCAMError: If the model has no nested ``tf.keras.Model`` layer at all.
    """
    nested = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if not nested:
        raise GradCAMError(
            f"Model '{model.name}' has no nested backbone sub-model; "
            "Grad-CAM expects the architecture produced by "
            "src.wildeye.models.architectures."
        )
    return max(nested, key=lambda m: m.count_params())


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    image_batch: tf.Tensor,
    class_index: int | None = None,
) -> np.ndarray:
    """Compute a Grad-CAM heatmap for one image.

    Args:
        model: The trained classifier (augmentation and ``preprocess_input``
            are part of the model's own graph, so this takes raw pixels).
        image_batch: A single-image batch, shape ``(1, H, W, 3)``, in raw
            ``[0, 255]`` pixel range -- the model applies its own
            preprocessing internally.
        class_index: Which class's score to explain. Defaults to the
            model's own top prediction for this image.

    Returns:
        A 2D float32 heatmap, normalized to ``[0, 1]``, at the spatial
        resolution of the backbone's final feature map (coarser than the
        input image -- resize before overlaying, see :func:`overlay_heatmap`).

    Raises:
        GradCAMError: If no gradient flows from the prediction back to the
            backbone's feature map (would indicate a disconnected graph).

    Implementation note: this deliberately does NOT build a new
    ``tf.keras.Model(inputs=model.input, outputs=base_model.output)`` to
    extract the intermediate feature map. In Keras 3, a sub-model's
    ``.output`` attribute refers to the tensor from *its own* standalone
    construction graph (created the moment ``tf.keras.applications.X(...)``
    was called), not the tensor from its later embedded call inside
    ``model`` -- building a Functional sub-model from it raises "Output ...
    is not connected to inputs". Instead, this replays ``model``'s own
    layers one at a time in eager mode inside the tape, which sidesteps
    that graph-identity ambiguity entirely and works identically across
    Keras versions.
    """
    base_model = _get_base_submodel(model)

    with tf.GradientTape() as tape:
        x = image_batch
        conv_output = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)
            if layer is base_model:
                conv_output = x
                tape.watch(conv_output)
        predictions = x

        if conv_output is None:
            raise GradCAMError(
                f"Backbone layer '{base_model.name}' was never encountered while "
                f"replaying model '{model.name}'s layers -- the model's layer "
                "order does not match the expected architecture."
            )

        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_output)
    if grads is None:
        raise GradCAMError(
            "Gradient of the class score w.r.t. the backbone's feature map "
            "was None -- the computation graph may be disconnected."
        )

    # Global-average-pool the gradients over H, W to get one importance
    # weight per channel, then take a weighted sum of the activation maps --
    # this is the core Grad-CAM operation from Selvaraju et al.
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)  # ReLU: keep only features that *increase* the class score
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / max_val if max_val > 0 else heatmap
    return heatmap.numpy().astype("float32")


def overlay_heatmap(
    original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """Resize a Grad-CAM heatmap to the original image and blend it as a color overlay.

    Args:
        original_image: The source image, ``(H, W, 3)``, uint8, RGB order.
        heatmap: Output of :func:`compute_gradcam_heatmap`, any spatial size.
        alpha: Blend strength of the heatmap over the original image.

    Returns:
        A ``(H, W, 3)`` uint8 RGB image with the heatmap overlaid.
    """
    if cv2 is None:
        raise ImportError("opencv-python-headless is required to overlay Grad-CAM heatmaps.")

    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (
        heatmap_color.astype("float32") * alpha + original_image.astype("float32") * (1 - alpha)
    )
    return np.clip(overlay, 0, 255).astype("uint8")


def generate_gradcam_gallery(
    model: tf.keras.Model,
    samples: list[tuple[np.ndarray, int, int]],
    class_names: list[str],
    output_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Generate and save Grad-CAM overlays for a curated list of samples.

    Args:
        model: The trained, shipped classifier.
        samples: A list of ``(image_uint8_HWC_RGB, true_label_idx, pred_label_idx)``
            tuples -- typically a correctly-classified and a misclassified
            example per species of interest (Section 6.3 of the build spec:
            this is what the model card's failure-analysis section draws
            from).
        class_names: Ordered class names.
        output_dir: Where to save the overlay PNGs. Defaults to
            ``config.CONFIG.paths.gradcam_samples_dir``.

    Returns:
        A list of manifest dicts (one per sample) with ``true_label``,
        ``pred_label``, ``correct`` and ``image_path`` -- also written to
        ``gradcam_manifest.json`` alongside the images, and consumed by the
        ``/model-insights`` route.
    """
    if cv2 is None:
        raise ImportError("opencv-python-headless is required to generate the Grad-CAM gallery.")

    output_dir = output_dir or CONFIG.paths.gradcam_samples_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for i, (image, true_idx, pred_idx) in enumerate(samples):
        batch = np.expand_dims(image.astype("float32"), axis=0)
        heatmap = compute_gradcam_heatmap(model, batch, class_index=pred_idx)
        overlay = overlay_heatmap(image, heatmap)

        correct = true_idx == pred_idx
        filename = f"gradcam_{i:03d}_{'correct' if correct else 'misclassified'}.png"
        out_path = output_dir / filename
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        manifest.append(
            {
                "image_path": f"gradcam_samples/{filename}",
                "true_label": class_names[true_idx],
                "pred_label": class_names[pred_idx],
                "correct": correct,
            }
        )
        logger.info("Saved Grad-CAM overlay: %s", out_path)

    manifest_path = output_dir / "gradcam_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
