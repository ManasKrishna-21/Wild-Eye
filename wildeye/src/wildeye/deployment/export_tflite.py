"""Edge-deployment export: TFLite conversion, quantization and benchmarking.

This project's realistic deployment target is a low-power edge device
(Raspberry Pi, a Coral Edge TPU, a trail-camera SoC), not a GPU server.
Training an accurate model and stopping there ignores that constraint
entirely -- this module is what turns a ``.keras`` checkpoint into
something that could actually ship to a camera, and measures what that
costs.

Produces three variants from one source model:
    1. Float32 TFLite      -- baseline conversion, no quantization.
    2. Dynamic-range int8  -- weights quantized, activations float32.
    3. Full-integer int8   -- weights AND activations quantized, using a
                               representative dataset. This is the variant
                               that actually runs on an Edge TPU.

And benchmarks all four (the original Keras model plus the three variants)
on file size, CPU inference latency, and test-set accuracy retention, so
the size/speed/accuracy tradeoff of each is a measured fact, not a claim.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
import tensorflow as tf

from config import CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkResult:
    """Size, latency and accuracy for one model variant."""

    variant: str
    file_size_mb: float
    latency_ms: float
    accuracy: float
    accuracy_delta_vs_original: float


def _representative_dataset_gen(
    dataset: tf.data.Dataset, num_samples: int
) -> Iterator[list[np.ndarray]]:
    """Yield single-image batches for TFLite's full-integer calibration.

    Full-integer quantization needs to see a sample of real input data to
    calibrate the activation ranges it will quantize to int8 -- this is
    that sample, drawn from the training split (never the test split,
    which must stay unseen by anything influencing the shipped model).

    Args:
        dataset: A batched ``tf.data`` dataset (e.g. the training set).
        num_samples: How many individual images to yield.

    Yields:
        Single-image, float32 batches of shape ``(1, H, W, 3)``.
    """
    count = 0
    for images, _ in dataset:
        for i in range(images.shape[0]):
            if count >= num_samples:
                return
            yield [tf.expand_dims(images[i], axis=0)]
            count += 1


def convert_float32(model: tf.keras.Model) -> bytes:
    """Convert a Keras model to TFLite with no quantization (baseline)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def convert_dynamic_range(model: tf.keras.Model) -> bytes:
    """Convert with dynamic-range quantization: int8 weights, float32 activations."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()


def convert_full_integer(
    model: tf.keras.Model, representative_dataset: tf.data.Dataset, num_samples: int
) -> bytes:
    """Convert with full-integer quantization: int8 weights AND activations.

    Args:
        model: The Keras model to convert.
        representative_dataset: A batched dataset to draw calibration
            samples from (use the training split).
        num_samples: How many calibration samples to draw.

    Returns:
        The serialized full-integer-quantized ``.tflite`` model bytes.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset_gen(
        representative_dataset, num_samples
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    return converter.convert()


def export_all_variants(
    model: tf.keras.Model, train_ds: tf.data.Dataset, output_dir: Path | None = None
) -> dict[str, Path]:
    """Export and save all three TFLite variants.

    Args:
        model: The trained, shipped Keras model.
        train_ds: The training ``tf.data`` dataset, used only to calibrate
            full-integer quantization.
        output_dir: Where to write the ``.tflite`` files. Defaults to
            ``config.CONFIG.paths.models_dir``.

    Returns:
        A mapping from variant name to the saved file path.
    """
    output_dir = output_dir or CONFIG.paths.models_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG.deployment

    variants = {
        "float32": convert_float32(model),
        "dynamic_range": convert_dynamic_range(model),
        "full_integer": convert_full_integer(model, train_ds, cfg.representative_dataset_size),
    }

    paths: dict[str, Path] = {}
    for name, tflite_bytes in variants.items():
        out_path = output_dir / f"species_classifier_{name}.tflite"
        out_path.write_bytes(tflite_bytes)
        paths[name] = out_path
        logger.info("Wrote %s (%.2f MB)", out_path, len(tflite_bytes) / (1024 * 1024))

    return paths


def _run_tflite_inference(interpreter: tf.lite.Interpreter, image: np.ndarray) -> np.ndarray:
    """Run one image through a TFLite interpreter and return the output tensor."""
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    batch = np.expand_dims(image, axis=0)
    if input_details["dtype"] == np.uint8:
        scale, zero_point = input_details["quantization"]
        batch = (batch / scale + zero_point).astype(np.uint8) if scale > 0 else batch.astype(np.uint8)
    else:
        batch = batch.astype(np.float32)

    interpreter.set_tensor(input_details["index"], batch)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])

    out_dtype = output_details["dtype"]
    if out_dtype == np.uint8:
        scale, zero_point = output_details["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale if scale > 0 else output.astype(np.float32)
    return output[0]


def benchmark_tflite_variant(
    tflite_path: Path,
    test_ds: tf.data.Dataset,
    img_size: tuple[int, int],
    warmup_runs: int = 10,
    latency_runs: int = 100,
) -> BenchmarkResult:
    """Measure file size, CPU latency and test-set accuracy for one TFLite model.

    Args:
        tflite_path: Path to a ``.tflite`` file.
        test_ds: The held-out test ``tf.data`` dataset (unbatched images are
            drawn from it for both latency timing and accuracy scoring).
        img_size: Model input spatial size, e.g. ``(224, 224)``.
        warmup_runs: Inference calls to discard before timing (lets any
            lazy initialization settle).
        latency_runs: Timed inference calls to average over.

    Returns:
        A :class:`BenchmarkResult` with ``accuracy_delta_vs_original`` left
        at 0.0 -- fill it in from the caller once the original model's
        accuracy is known (see :func:`run_full_benchmark`).
    """
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    file_size_mb = tflite_path.stat().st_size / (1024 * 1024)

    dummy = np.random.uniform(0, 255, size=(*img_size, 3)).astype(np.float32)
    for _ in range(warmup_runs):
        _run_tflite_inference(interpreter, dummy)

    start = time.perf_counter()
    for _ in range(latency_runs):
        _run_tflite_inference(interpreter, dummy)
    latency_ms = ((time.perf_counter() - start) / latency_runs) * 1000.0

    correct = 0
    total = 0
    for images, labels in test_ds.unbatch():
        pred = _run_tflite_inference(interpreter, images.numpy())
        if int(np.argmax(pred)) == int(np.argmax(labels.numpy())):
            correct += 1
        total += 1
    accuracy = correct / total if total > 0 else float("nan")

    return BenchmarkResult(
        variant=tflite_path.stem,
        file_size_mb=file_size_mb,
        latency_ms=latency_ms,
        accuracy=accuracy,
        accuracy_delta_vs_original=0.0,
    )


def run_full_benchmark(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    img_size: tuple[int, int],
    original_accuracy: float,
    original_file_size_mb: float,
    original_latency_ms: float,
) -> list[dict[str, object]]:
    """Export every TFLite variant, benchmark each, and write results to disk.

    Args:
        model: The trained, shipped Keras model.
        train_ds: Training dataset, used for int8 calibration.
        test_ds: Held-out test dataset, used for latency and accuracy.
        img_size: Model input spatial size.
        original_accuracy: The already-computed Keras-model test accuracy,
            included as the ``"keras_original"`` baseline row.
        original_file_size_mb: The ``.keras`` file's size on disk.
        original_latency_ms: The ``.keras`` model's own CPU latency, as
            measured by ``src.wildeye.models.train._measure_latency_ms``.

    Returns:
        A list of result dicts (one per variant, including the original),
        also merged into ``experiments/results.json`` under
        ``"deployment_benchmark"``.
    """
    paths = export_all_variants(model, train_ds)

    results: list[dict[str, object]] = [
        asdict(
            BenchmarkResult(
                variant="keras_original",
                file_size_mb=original_file_size_mb,
                latency_ms=original_latency_ms,
                accuracy=original_accuracy,
                accuracy_delta_vs_original=0.0,
            )
        )
    ]

    cfg = CONFIG.deployment
    for name, path in paths.items():
        result = benchmark_tflite_variant(
            path, test_ds, img_size, cfg.latency_warmup_runs, cfg.latency_benchmark_runs
        )
        result = BenchmarkResult(
            variant=name,
            file_size_mb=result.file_size_mb,
            latency_ms=result.latency_ms,
            accuracy=result.accuracy,
            accuracy_delta_vs_original=result.accuracy - original_accuracy,
        )
        results.append(asdict(result))
        logger.info(
            "[%s] size=%.2fMB latency=%.2fms accuracy=%.4f (delta=%+.4f)",
            name, result.file_size_mb, result.latency_ms, result.accuracy,
            result.accuracy_delta_vs_original,
        )

    # Ship the variant with the best size/latency/accuracy tradeoff: prefer
    # full-integer (smallest, fastest, edge-accelerator-compatible) unless
    # it costs more than 2 accuracy points versus dynamic-range -- stated
    # explicitly here rather than silently always picking one.
    tflite_only = [r for r in results if r["variant"] != "keras_original"]
    full_int = next((r for r in tflite_only if r["variant"] == "full_integer"), None)
    dynamic = next((r for r in tflite_only if r["variant"] == "dynamic_range"), None)
    if full_int and dynamic and (dynamic["accuracy"] - full_int["accuracy"]) > 0.02:
        shipped = dynamic
        reason = (
            "dynamic_range chosen over full_integer: full-integer quantization "
            f"cost {(dynamic['accuracy'] - full_int['accuracy']):.1%} accuracy, "
            "more than the 2-point tolerance for this deployment."
        )
    elif full_int:
        shipped = full_int
        reason = "full_integer chosen: smallest file size and fastest latency within accuracy tolerance -- compatible with edge accelerators (e.g. Coral Edge TPU)."
    else:
        shipped = max(tflite_only, key=lambda r: r["accuracy"])
        reason = f"{shipped['variant']} chosen as the best available variant."

    shipped_path = CONFIG.paths.models_dir / f"species_classifier_{shipped['variant']}.tflite"
    if shipped_path.exists():
        CONFIG.paths.shipped_tflite.write_bytes(shipped_path.read_bytes())
        logger.info("Shipped TFLite variant: %s -> %s", shipped["variant"], CONFIG.paths.shipped_tflite)

    payload: dict[str, object] = {}
    if CONFIG.paths.results_json.exists():
        payload = json.loads(CONFIG.paths.results_json.read_text(encoding="utf-8"))
    payload["deployment_benchmark"] = results
    payload["deployment_shipped"] = {"variant": shipped["variant"], "reason": reason}
    CONFIG.paths.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return results


def run_full_evaluation_and_deployment() -> None:
    """End-to-end post-training step: evaluate, Grad-CAM gallery, TFLite benchmark.

    Run after ``python -m src.wildeye.models.train`` has produced
    ``models/species_classifier.keras`` and ``experiments/results.json``:

        python -m src.wildeye.deployment.export_tflite

    Loads the shipped model, computes the full evaluation-metrics suite,
    generates a curated Grad-CAM gallery (up to 10 correct + 10
    misclassified samples, spread across species), then exports and
    benchmarks every TFLite variant -- merging all of it into
    ``experiments/results.json`` so ``/model-insights`` and
    ``MODEL_CARD.md`` have real numbers, not placeholders.
    """
    import numpy as np

    # Imported here, not at module scope, to avoid a circular import
    # (src.wildeye.models.train already imports from this module's
    # sibling package at import time in some call paths).
    from src.wildeye.evaluation.gradcam import generate_gradcam_gallery
    from src.wildeye.evaluation.metrics import evaluate_model, save_evaluation
    from src.wildeye.models.train import _build_datasets, _measure_latency_ms

    logging.basicConfig(level=logging.INFO)

    if not CONFIG.paths.results_json.exists():
        raise RuntimeError(
            f"{CONFIG.paths.results_json} not found. Run "
            "`python -m src.wildeye.models.train` first."
        )
    classes = json.loads(CONFIG.paths.class_names_json.read_text(encoding="utf-8"))
    shipped_model = tf.keras.models.load_model(CONFIG.paths.shipped_model)

    train_ds, _, test_ds = _build_datasets(classes)

    logger.info("Evaluating shipped model on the held-out test set ...")
    result = evaluate_model(shipped_model, test_ds, classes)
    logger.info(
        "accuracy=%.3f macro_f1=%.3f roc_auc=%.3f pr_auc=%.3f",
        result.accuracy, result.macro_f1, result.macro_roc_auc, result.macro_pr_auc,
    )
    save_evaluation(result, classes)

    logger.info("Curating Grad-CAM samples ...")
    samples: list[tuple[np.ndarray, int, int]] = []
    correct_seen: set[int] = set()
    wrong_seen: set[int] = set()
    for images, labels in test_ds.unbatch():
        img_np = images.numpy().astype("uint8")
        true_idx = int(np.argmax(labels.numpy()))
        pred = shipped_model.predict(np.expand_dims(images.numpy(), 0), verbose=0)
        pred_idx = int(np.argmax(pred[0]))
        correct = true_idx == pred_idx

        if correct and true_idx not in correct_seen and len(correct_seen) < 10:
            samples.append((img_np, true_idx, pred_idx))
            correct_seen.add(true_idx)
        elif not correct and true_idx not in wrong_seen and len(wrong_seen) < 10:
            samples.append((img_np, true_idx, pred_idx))
            wrong_seen.add(true_idx)

        if len(correct_seen) >= 10 and len(wrong_seen) >= 10:
            break

    manifest = generate_gradcam_gallery(shipped_model, samples, classes)
    logger.info("Generated %d Grad-CAM overlays", len(manifest))

    logger.info("Exporting and benchmarking TFLite variants ...")
    original_latency = _measure_latency_ms(shipped_model, CONFIG.data.img_size)
    original_size_mb = CONFIG.paths.shipped_model.stat().st_size / (1024 * 1024)
    run_full_benchmark(
        shipped_model, train_ds, test_ds, CONFIG.data.img_size,
        original_accuracy=result.accuracy,
        original_file_size_mb=original_size_mb,
        original_latency_ms=original_latency,
    )
    logger.info("Done. See %s", CONFIG.paths.results_json)


if __name__ == "__main__":
    run_full_evaluation_and_deployment()
