"""Classification metrics beyond a single accuracy headline.

A test-set accuracy number alone hides which species the model actually
struggles with, and on an imbalanced 90-class set it can be misleadingly
high (a model that is merely "good at the common classes" scores well on
overall accuracy while quietly failing the rare ones). Every function here
exists to surface that detail rather than average it away.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from config import CONFIG

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationResult:
    """Everything computed for one trained model against one test set."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    macro_roc_auc: float
    macro_pr_auc: float
    per_class_report: dict[str, dict[str, float]]
    confusion: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray


def collect_predictions(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a model over a batched ``tf.data`` dataset of (image, one-hot label) pairs.

    Args:
        model: A trained Keras classifier with a softmax output.
        dataset: Batched dataset yielding one-hot-encoded labels, as built
            by ``image_dataset_from_directory(..., label_mode="categorical")``.

    Returns:
        A tuple ``(y_true, y_pred, y_proba)``: integer ground-truth labels,
        integer predicted labels, and the full softmax probability matrix
        (needed for ROC-AUC / PR-AUC, which argmax alone cannot give you).
    """
    y_true_batches: list[np.ndarray] = []
    y_proba_batches: list[np.ndarray] = []

    for images, labels in dataset:
        probs = model.predict(images, verbose=0)
        y_true_batches.append(np.argmax(labels.numpy(), axis=1))
        y_proba_batches.append(probs)

    y_true = np.concatenate(y_true_batches)
    y_proba = np.concatenate(y_proba_batches)
    y_pred = np.argmax(y_proba, axis=1)
    return y_true, y_pred, y_proba


def evaluate_model(
    model: tf.keras.Model, dataset: tf.data.Dataset, class_names: list[str]
) -> EvaluationResult:
    """Compute the full metrics suite for one model against one dataset.

    Args:
        model: A trained Keras classifier.
        dataset: The held-out test (or val) ``tf.data`` dataset.
        class_names: Ordered class names matching the label index.

    Returns:
        An :class:`EvaluationResult` with every metric needed for
        ``/model-insights`` and ``MODEL_CARD.md``.
    """
    y_true, y_pred, y_proba = collect_predictions(model, dataset)
    num_classes = len(class_names)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    accuracy = float(report["accuracy"])
    macro_f1 = float(report["macro avg"]["f1-score"])
    weighted_f1 = float(report["weighted avg"]["f1-score"])

    # One-vs-rest ROC-AUC / PR-AUC, macro-averaged. Classes absent from this
    # particular split (can happen on a very small per-class test set) are
    # skipped rather than silently scored as 0 or crashing the whole call.
    y_true_onehot = np.eye(num_classes)[y_true]
    present = y_true_onehot.sum(axis=0) > 0
    if present.any():
        macro_roc_auc = float(
            roc_auc_score(
                y_true_onehot[:, present], y_proba[:, present], average="macro"
            )
        )
        macro_pr_auc = float(
            average_precision_score(
                y_true_onehot[:, present], y_proba[:, present], average="macro"
            )
        )
    else:
        macro_roc_auc = float("nan")
        macro_pr_auc = float("nan")
        logger.warning("No class had any positive examples in this split; AUC metrics are undefined.")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return EvaluationResult(
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_roc_auc=macro_roc_auc,
        macro_pr_auc=macro_pr_auc,
        per_class_report={k: v for k, v in report.items() if k in class_names},
        confusion=cm,
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
    )


def most_confused_pairs(
    result: EvaluationResult, class_names: list[str], top_n: int = 15
) -> list[str]:
    """Return the ``top_n`` classes with the highest row-normalized misclassification rate.

    Used to subset the full confusion matrix down to a readable heatmap --
    plotting all 90x90 cells is not legible, but the classes the model
    actually confuses are exactly what a reviewer wants to see.

    Args:
        result: An :class:`EvaluationResult`.
        class_names: Ordered class names matching the confusion matrix axes.
        top_n: How many classes to keep.

    Returns:
        The worst-performing ``top_n`` class names, most-confused first.
    """
    cm = result.confusion.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0  # avoid div-by-zero for an absent class
    normalized = cm / row_sums
    misclass_rate = 1.0 - np.diag(normalized)
    worst_idx = np.argsort(misclass_rate)[-top_n:][::-1]
    return [class_names[i] for i in worst_idx]


def worst_performing_classes(
    result: EvaluationResult, n: int = 5
) -> list[tuple[str, float]]:
    """Return the ``n`` classes with the lowest F1-score, for the model card.

    Args:
        result: An :class:`EvaluationResult`.
        n: How many classes to return.

    Returns:
        A list of ``(class_name, f1_score)`` tuples, worst first.
    """
    scored = [
        (name, metrics["f1-score"])
        for name, metrics in result.per_class_report.items()
        if isinstance(metrics, dict) and "f1-score" in metrics
    ]
    return sorted(scored, key=lambda pair: pair[1])[:n]


def evaluation_result_to_json(result: EvaluationResult, class_names: list[str]) -> dict[str, Any]:
    """Serialize an :class:`EvaluationResult` for ``experiments/results.json``.

    Only JSON-safe scalars/lists are kept; the raw prediction arrays stay
    in memory for Grad-CAM / further analysis but are not persisted.
    """
    return {
        "accuracy": result.accuracy,
        "macro_f1": result.macro_f1,
        "weighted_f1": result.weighted_f1,
        "macro_roc_auc": result.macro_roc_auc,
        "macro_pr_auc": result.macro_pr_auc,
        "per_class_f1": {
            name: result.per_class_report[name]["f1-score"]
            for name in class_names
            if name in result.per_class_report
        },
        "most_confused_classes": most_confused_pairs(result, class_names),
        "worst_classes": worst_performing_classes(result),
        "confusion_matrix": result.confusion.tolist(),
    }


def save_evaluation(result: EvaluationResult, class_names: list[str], key: str = "evaluation") -> None:
    """Merge an evaluation result into ``experiments/results.json`` under ``key``."""
    payload: dict[str, Any] = {}
    if CONFIG.paths.results_json.exists():
        payload = json.loads(CONFIG.paths.results_json.read_text(encoding="utf-8"))
    payload[key] = evaluation_result_to_json(result, class_names)
    CONFIG.paths.experiments_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote evaluation metrics to %s under key '%s'", CONFIG.paths.results_json, key)
