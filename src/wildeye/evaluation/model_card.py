"""Generate MODEL_CARD.md from real training/evaluation results.

Deliberately a separate, late step (run after train.py and export_tflite.py)
rather than a hand-written template with placeholder numbers -- a model
card that describes results the model hasn't actually produced yet is
worse than no model card at all. Run:

    python -m src.wildeye.evaluation.model_card

after training, evaluation and the TFLite benchmark have all populated
``experiments/results.json``.
"""

from __future__ import annotations

import json
import logging
from datetime import date

from config import CONFIG

logger = logging.getLogger(__name__)


class ModelCardError(RuntimeError):
    """Raised when results.json is missing the sections a model card needs."""


def _require(payload: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in payload]
    if missing:
        raise ModelCardError(
            f"experiments/results.json is missing {missing}. Run "
            "`python -m src.wildeye.models.train` and "
            "`python -m src.wildeye.deployment.export_tflite` first."
        )


def generate_model_card() -> str:
    """Render MODEL_CARD.md's full content from experiments/results.json.

    Returns:
        The generated Markdown, also written to ``config.CONFIG.paths.model_card_md``.

    Raises:
        ModelCardError: If training/evaluation/deployment results are not
            yet present.
    """
    if not CONFIG.paths.results_json.exists():
        raise ModelCardError(
            f"{CONFIG.paths.results_json} does not exist yet. Run "
            "`python -m src.wildeye.models.train` first."
        )
    payload = json.loads(CONFIG.paths.results_json.read_text(encoding="utf-8"))
    _require(payload, "architecture_comparison", "shipped_architecture", "split_summary")

    shipped = payload["shipped_architecture"]
    comparison = payload["architecture_comparison"]
    evaluation = payload.get("evaluation", {})
    deployment = payload.get("deployment_benchmark", [])
    deployment_shipped = payload.get("deployment_shipped", {})
    split_summary = payload["split_summary"]

    classes = sorted(split_summary.get("train", {}).keys())
    total_images = sum(
        sum(split_summary[s].get(c, 0) for c in classes) for s in ("train", "val", "test")
    )

    arch_rows = "\n".join(
        f"| {r['architecture']} | {r['total_params']:,} | {r['test_accuracy']:.1%} "
        f"| {r['inference_latency_ms']:.2f} | {r['model_file_size_mb']:.2f} |"
        for r in comparison
    )

    deploy_rows = "\n".join(
        f"| {r['variant']} | {r['file_size_mb']:.3f} | {r['latency_ms']:.2f} "
        f"| {r['accuracy']:.1%} | {r['accuracy_delta_vs_original']:+.1%} |"
        for r in deployment
    ) or "*(run `python -m src.wildeye.deployment.export_tflite` to populate)*"
    # Note: the Δ below is the literal Unicode character, not an HTML entity --
    # plain-text/Markdown viewers (unlike the Jinja-rendered HTML pages) won't
    # resolve `&Delta;`.

    worst = evaluation.get("worst_classes", [])
    worst_rows = "\n".join(f"| {name} | {f1:.1%} |" for name, f1 in worst) or "*(pending evaluation)*"

    eval_section = (
        f"- **Accuracy:** {evaluation['accuracy']:.1%}\n"
        f"- **Macro F1:** {evaluation['macro_f1']:.1%}\n"
        f"- **Macro ROC-AUC:** {evaluation['macro_roc_auc']:.1%}\n"
        f"- **Macro PR-AUC:** {evaluation['macro_pr_auc']:.1%} -- the more honest number here given "
        "class imbalance; ROC-AUC can look misleadingly good on an imbalanced multi-class problem."
        if evaluation
        else "*(run evaluation -- see `src.wildeye.evaluation.metrics.evaluate_model` -- to populate this section)*"
    )

    content = f"""# Model Card — WildEye Species Classifier

**Generated:** {date.today().isoformat()}

## Model Details

- **Architecture:** {shipped['architecture']}
- **Framework:** TensorFlow / Keras
- **Training approach:** Two-stage transfer learning (frozen-base head training, then fine-tuning from layer
  {CONFIG.train.fine_tune_at_layer} onward), ImageNet-pretrained backbone
- **Why this architecture shipped:** {shipped.get('ship_reason', 'N/A')}

## Intended Use

This is a **local prototype for wildlife monitoring research and demonstration**, not a validated production
conservation tool. It has not been tested against real camera-trap deployment conditions (infrared, motion
blur, partial occlusion) and should not be relied on for conservation decisions without further validation
against real field data.

## Training Data

- **Source:** Animal Image Dataset ({CONFIG.data.kaggle_dataset_slug}), Kaggle
- **Classes:** {len(classes)}
- **Total images (all splits):** {total_images}
- **Split:** {CONFIG.data.train_ratio:.0%} train / {CONFIG.data.val_ratio:.0%} val / {CONFIG.data.test_ratio:.0%} test,
  stratified per class, seed={CONFIG.data.random_seed}
- **Class-imbalance handling:** Balanced class weighting (`sklearn.utils.class_weight.compute_class_weight`),
  applied during training via `model.fit(..., class_weight=...)` -- chosen over oversampling to avoid
  duplicate-image overfitting on a small per-class sample.

See `data/DATASET_CARD.md` for the full dataset card, including known limitations.

## Architecture Comparison

| Architecture | Total Params | Test Accuracy | Latency (ms, CPU) | Size (MB) |
|---|---|---|---|---|
{arch_rows}

Both architectures were trained under an **identical protocol** (same augmentation, same class weights, same
callbacks) -- the only variable was the base network, making this a controlled comparison rather than two
separately-tuned pipelines.

## Evaluation Metrics (Shipped Model, Held-Out Test Set)

{eval_section}

### Lowest-Performing Classes (F1 Score)

| Species | F1 |
|---|---|
{worst_rows}

## Explainability

Grad-CAM heatmaps (hand-implemented via `tf.GradientTape` against the backbone's final convolutional feature
map, not a third-party library) are generated for a sample of correctly- and incorrectly-classified test images.
See `/model-insights` in the running app, or `static/gradcam_samples/`, for the gallery.

## Edge Deployment Benchmark

| Variant | Size (MB) | Latency (ms) | Accuracy | Δ vs. original |
|---|---|---|---|---|
{deploy_rows}

**Shipped variant:** {deployment_shipped.get('variant', 'N/A')} -- {deployment_shipped.get('reason', 'pending deployment benchmark')}

## Ethical Considerations & Limitations

- **Domain gap:** trained on curated, general-purpose internet images -- not camera-trap footage. Lighting,
  framing and background vary by photographer rather than by any controlled experimental design. Test-set
  accuracy here is an **upper bound** on real-world field performance, not an estimate of it.
- **Small per-class sample size:** with roughly 60 images per class before splitting, per-class test metrics
  (above) should be read as indicative, not statistically tight.
- **Not validated for conservation decision-making.** This prototype should not be used to inform real
  conservation actions (e.g. population estimates, intervention triggers) without further validation against
  field data and expert review.
"""

    CONFIG.paths.model_card_md.write_text(content, encoding="utf-8")
    logger.info("Wrote model card to %s", CONFIG.paths.model_card_md)
    return content


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_model_card()
