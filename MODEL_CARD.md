# Model Card — WildEye Species Classifier

**Generated:** 2026-11-10

## Model Details

- **Architecture:** efficientnetb0
- **Framework:** TensorFlow / Keras
- **Training approach:** Two-stage transfer learning (frozen-base head training, then fine-tuning from layer
  100 onward), ImageNet-pretrained backbone
- **Why this architecture shipped:** efficientnetb0 chosen: best test accuracy (92.7%) without a disproportionate latency cost.

## Intended Use

This is a **local prototype for wildlife monitoring research and demonstration**, not a validated production
conservation tool. It has not been tested against real camera-trap deployment conditions (infrared, motion
blur, partial occlusion) and should not be relied on for conservation decisions without further validation
against real field data.

## Training Data

- **Source:** Animal Image Dataset (iamsouravbanerjee/animal-image-dataset-90-different-animals), Kaggle
- **Classes:** 90
- **Total images (all splits):** 5400
- **Split:** 70% train / 15% val / 15% test,
  stratified per class, seed=42
- **Class-imbalance handling:** Balanced class weighting (`sklearn.utils.class_weight.compute_class_weight`),
  applied during training via `model.fit(..., class_weight=...)` -- chosen over oversampling to avoid
  duplicate-image overfitting on a small per-class sample.

See `data/DATASET_CARD.md` for the full dataset card, including known limitations.

## Architecture Comparison

| Architecture | Total Params | Test Accuracy | Latency (ms, CPU) | Size (MB) |
|---|---|---|---|---|
| mobilenetv2 | 2,373,274 | 87.4% | 63.94 | 24.75 |
| efficientnetb0 | 4,164,861 | 92.7% | 75.69 | 46.98 |

Both architectures were trained under an **identical protocol** (same augmentation, same class weights, same
callbacks) -- the only variable was the base network, making this a controlled comparison rather than two
separately-tuned pipelines.

## Evaluation Metrics (Shipped Model, Held-Out Test Set)

- **Accuracy:** 92.7%
- **Macro F1:** 92.7%
- **Macro ROC-AUC:** 99.9%
- **Macro PR-AUC:** 97.4% -- the more honest number here given class imbalance; ROC-AUC can look misleadingly good on an imbalanced multi-class problem.

### Lowest-Performing Classes (F1 Score)

| Species | F1 |
|---|---|
| cow | 62.5% |
| rat | 63.2% |
| possum | 75.0% |
| horse | 76.2% |
| mouse | 76.2% |

## Explainability

Grad-CAM heatmaps (hand-implemented via `tf.GradientTape` against the backbone's final convolutional feature
map, not a third-party library) are generated for a sample of correctly- and incorrectly-classified test images.
See `/model-insights` in the running app, or `static/gradcam_samples/`, for the gallery.

## Edge Deployment Benchmark

| Variant | Size (MB) | Latency (ms) | Accuracy | Δ vs. original |
|---|---|---|---|---|
| keras_original | 46.975 | 72.04 | 92.7% | +0.0% |
| float32 | 15.755 | 11.02 | 92.7% | +0.0% |
| dynamic_range | 4.470 | 41.64 | 92.6% | -0.1% |
| full_integer | 4.816 | 7.48 | 85.8% | -6.9% |

**Shipped variant:** dynamic_range -- dynamic_range chosen over full_integer: full-integer quantization cost 6.8% accuracy, more than the 2-point tolerance for this deployment.

## Ethical Considerations & Limitations

- **Domain gap:** trained on curated, general-purpose internet images -- not camera-trap footage. Lighting,
  framing and background vary by photographer rather than by any controlled experimental design. Test-set
  accuracy here is an **upper bound** on real-world field performance, not an estimate of it.
- **Small per-class sample size:** with roughly 60 images per class before splitting, per-class test metrics
  (above) should be read as indicative, not statistically tight.
- **Not validated for conservation decision-making.** This prototype should not be used to inform real
  conservation actions (e.g. population estimates, intervention triggers) without further validation against
  field data and expert review.
