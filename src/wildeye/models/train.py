"""Shared two-stage training loop, used identically by every architecture.

Run as a script to train and benchmark both MobileNetV2 and EfficientNetB0
back to back, writing a controlled comparison to ``experiments/results.json``:

    python -m src.wildeye.models.train

Or import ``train_architecture`` to train one architecture at a time from
a notebook.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import tensorflow as tf

from config import CONFIG
from src.wildeye.data.prepare import prepare_dataset
from src.wildeye.models.architectures import ARCHITECTURE_REGISTRY, BuiltModel

logger = logging.getLogger(__name__)


def _build_datasets(classes: list[str]) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load train/val/test as tf.data pipelines, cached and prefetched."""
    cfg = CONFIG.data
    split_dir = CONFIG.paths.dataset_split_dir
    autotune = tf.data.AUTOTUNE

    def _load(split: str, shuffle: bool) -> tf.data.Dataset:
        ds = tf.keras.utils.image_dataset_from_directory(
            split_dir / split,
            image_size=cfg.img_size,
            batch_size=cfg.batch_size,
            label_mode="categorical",
            shuffle=shuffle,
            seed=cfg.random_seed if shuffle else None,
            class_names=classes,
        )
        return ds.cache().prefetch(autotune)

    return _load("train", True), _load("val", False), _load("test", False)


def _count_params(model: tf.keras.Model) -> tuple[int, int]:
    """Return (total_params, trainable_params) for a Keras model."""
    total = model.count_params()
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    return int(total), int(trainable)


def _measure_latency_ms(model: tf.keras.Model, img_size: tuple[int, int], runs: int = 50) -> float:
    """Mean single-image CPU inference latency, in milliseconds."""
    dummy = tf.random.uniform((1, *img_size, 3), 0, 255, dtype=tf.float32)
    for _ in range(5):  # warm-up
        model.predict(dummy, verbose=0)
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, verbose=0)
    elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def train_architecture(
    architecture_name: str,
    classes: list[str],
    class_weights: dict[int, float],
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
) -> dict[str, Any]:
    """Run the full two-stage training + evaluation protocol for one architecture.

    Args:
        architecture_name: Key into ``ARCHITECTURE_REGISTRY``
            (``"mobilenetv2"`` or ``"efficientnetb0"``).
        classes: Ordered class names.
        class_weights: Per-class-index weights from
            ``prepare.compute_class_weights``.
        train_ds, val_ds, test_ds: Prebuilt ``tf.data`` pipelines.

    Returns:
        A result dict suitable for direct inclusion in
        ``experiments/results.json``.
    """
    if architecture_name not in ARCHITECTURE_REGISTRY:
        raise ValueError(
            f"Unknown architecture '{architecture_name}'. "
            f"Choose from {list(ARCHITECTURE_REGISTRY)}."
        )

    train_cfg = CONFIG.train
    num_classes = len(classes)
    built: BuiltModel = ARCHITECTURE_REGISTRY[architecture_name](num_classes)
    model = built.model

    loss = (
        tf.keras.losses.CategoricalFocalCrossentropy()
        if train_cfg.use_focal_loss
        else "categorical_crossentropy"
    )

    checkpoint_path = CONFIG.paths.models_dir / f"{architecture_name}_best.keras"
    stage1_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint_path), save_best_only=True, monitor="val_accuracy"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=train_cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
    ]

    logger.info("[%s] Stage 1: training head, base frozen", architecture_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=train_cfg.stage1_learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    stage1_start = time.perf_counter()
    stage1_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=train_cfg.stage1_epochs,
        class_weight=class_weights,
        callbacks=stage1_callbacks,
    )
    stage1_time = time.perf_counter() - stage1_start
    stage1_epochs_ran = len(stage1_history.history["loss"])

    logger.info("[%s] Stage 2: fine-tuning from layer %d", architecture_name, train_cfg.fine_tune_at_layer)
    built.base_model.trainable = True
    for layer in built.base_model.layers[: train_cfg.fine_tune_at_layer]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=train_cfg.stage2_learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    stage2_start = time.perf_counter()
    stage2_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=train_cfg.stage2_epochs,
        class_weight=class_weights,
        callbacks=stage1_callbacks,
    )
    stage2_time = time.perf_counter() - stage2_start
    stage2_epochs_ran = len(stage2_history.history["loss"])

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    total_params, trainable_params_stage2 = _count_params(model)
    latency_ms = _measure_latency_ms(model, CONFIG.data.img_size)
    model.save(checkpoint_path)
    file_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)

    total_epochs = stage1_epochs_ran + stage2_epochs_ran
    total_time = stage1_time + stage2_time

    return {
        "architecture": architecture_name,
        "total_params": total_params,
        "trainable_params_stage2": trainable_params_stage2,
        "stage1_epochs_ran": stage1_epochs_ran,
        "stage2_epochs_ran": stage2_epochs_ran,
        "avg_seconds_per_epoch": total_time / max(total_epochs, 1),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "inference_latency_ms": latency_ms,
        "model_file_size_mb": file_size_mb,
        "checkpoint_path": str(checkpoint_path),
    }


def choose_shipped_architecture(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick which trained architecture becomes the shipped model.

    Decision rule (stated explicitly, not left implicit): prefer the
    architecture with the higher test accuracy *unless* it costs more than
    1.5x the inference latency of the faster architecture for less than a
    3-point accuracy gain -- in which case the faster model ships, since
    this system's realistic deployment target (Section 7) is an edge
    device, not a GPU server.

    Args:
        results: One result dict per trained architecture, as returned by
            ``train_architecture``.

    Returns:
        The chosen result dict, with a ``"ship_reason"`` key added.
    """
    by_accuracy = sorted(results, key=lambda r: r["test_accuracy"], reverse=True)
    best_acc, second_acc = by_accuracy[0], by_accuracy[1] if len(by_accuracy) > 1 else by_accuracy[0]

    accuracy_gap = best_acc["test_accuracy"] - second_acc["test_accuracy"]
    latency_ratio = best_acc["inference_latency_ms"] / max(second_acc["inference_latency_ms"], 1e-6)

    if accuracy_gap < 0.03 and latency_ratio > 1.5:
        chosen = second_acc
        reason = (
            f"{second_acc['architecture']} chosen over {best_acc['architecture']}: "
            f"only {accuracy_gap:.1%} less accurate but "
            f"{latency_ratio:.1f}x faster at inference -- favors the edge-deployment target."
        )
    else:
        chosen = best_acc
        reason = (
            f"{best_acc['architecture']} chosen: best test accuracy "
            f"({best_acc['test_accuracy']:.1%}) without a disproportionate latency cost."
        )

    chosen = dict(chosen)
    chosen["ship_reason"] = reason
    return chosen


def run_full_comparison() -> None:
    """Train every registered architecture, compare, and ship the winner."""
    logging.basicConfig(level=logging.INFO)
    CONFIG.paths.ensure_all()

    classes, split_summary, class_weights = prepare_dataset()
    train_ds, val_ds, test_ds = _build_datasets(classes)

    results = []
    for arch_name in ARCHITECTURE_REGISTRY:
        result = train_architecture(arch_name, classes, class_weights, train_ds, val_ds, test_ds)
        results.append(result)
        logger.info("[%s] test_accuracy=%.4f latency=%.2fms size=%.2fMB",
                     arch_name, result["test_accuracy"], result["inference_latency_ms"],
                     result["model_file_size_mb"])

    chosen = choose_shipped_architecture(results)
    shipped_src = Path(chosen["checkpoint_path"])
    shipped_src_model = tf.keras.models.load_model(shipped_src)
    shipped_src_model.save(CONFIG.paths.shipped_model)
    logger.info("Shipped model: %s (%s)", chosen["architecture"], chosen["ship_reason"])

    CONFIG.paths.class_names_json.write_text(json.dumps(classes), encoding="utf-8")

    results_payload: dict[str, Any] = {}
    if CONFIG.paths.results_json.exists():
        results_payload = json.loads(CONFIG.paths.results_json.read_text(encoding="utf-8"))

    results_payload["architecture_comparison"] = results
    results_payload["shipped_architecture"] = chosen
    results_payload["class_weights"] = class_weights
    results_payload["split_summary"] = split_summary
    CONFIG.paths.experiments_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.results_json.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    logger.info("Wrote %s", CONFIG.paths.results_json)


if __name__ == "__main__":
    run_full_comparison()
