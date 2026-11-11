# WildEye — Deep-Learning Wildlife Monitoring System

Continuous manual observation of local wildlife is time-consuming and can disturb animals in their natural
habitats. WildEye automates it: a motion-detection + image-classification pipeline that watches a video feed
(a recorded clip or a live webcam), flags moving subjects, identifies the species, and logs every sighting with
a timestamp and confidence score — summarized on a live dashboard.

Beyond the detection pipeline itself, this project is built to demonstrate applied deep-learning practice end to
end: a **controlled architecture comparison** (MobileNetV2 vs. EfficientNetB0) under an identical training
protocol, **explicit class-imbalance handling**, **Grad-CAM explainability** hand-rolled from `tf.GradientTape`,
and **edge-deployment readiness** via TFLite export and benchmarking (float32 / dynamic-range / full-integer
quantization). See [`MODEL_CARD.md`](MODEL_CARD.md) for the full write-up once training has run.

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌──────────────┐     ┌─────────┐     ┌───────────┐
│ Camera feed │ --> │ Motion detection │ --> │  Crop region │ --> │ Classify│ --> │ Log + CSV │
│ (clip / cam)│     │   (OpenCV MOG2)  │     │              │     │(MobileNet│     │           │
└─────────────┘     └──────────────────┘     └──────────────┘     │ V2 / Eff│     └─────┬─────┘
                                                                    │NetB0)   │           │
                                                                    └─────────┘           v
                                                                              ┌───────────────────┐
                                                                              │ Flask dashboard /  │
                                                                              │ model-insights page│
                                                                              └───────────────────┘
```

## Setup

```bash
git clone <this-repo>
cd wildeye
pip install -r requirements.txt
```

### 1. Get the dataset and train

```bash
# Requires Kaggle API credentials, in either format:
#   (a) new-style access token -- export KAGGLE_API_TOKEN=... (from
#       https://www.kaggle.com/settings/api), or save it to
#       ~/.kaggle/access_token
#   (b) legacy API key -- place kaggle.json in ~/.kaggle/, or set
#       KAGGLE_USERNAME / KAGGLE_KEY as environment variables
python -m src.wildeye.models.train
```

This downloads the [Animal Image Dataset (90 species)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals),
runs the stratified train/val/test split with class-weight computation, trains **both** MobileNetV2 and
EfficientNetB0 under an identical two-stage transfer-learning protocol, and ships the better tradeoff to
`models/species_classifier.keras`. Results land in `experiments/results.json`.

> **Note:** training two architectures from scratch on CPU takes a while. A GPU runtime (e.g. Colab) is
> recommended for the full run; `notebooks/01_train_and_benchmark.ipynb` is a thin wrapper around the same
> `src/wildeye` modules for that purpose.

### 2. Run evaluation, Grad-CAM and the edge-deployment benchmark

```bash
python -m src.wildeye.deployment.export_tflite
```

Generates the Grad-CAM gallery, computes the full metrics suite (accuracy, macro-F1, ROC-AUC, PR-AUC), exports
and benchmarks all three TFLite variants, and merges everything into `experiments/results.json`.

### 3. Run the app

```bash
python app.py
```

Open `http://localhost:5000`:

| Route | What it does |
|---|---|
| `/` | Detection dashboard — species frequency, time series, source breakdown |
| `/live` | Webcam capture-and-classify (click-to-capture) |
| `/upload` | Upload a video clip, run the full motion + classification pipeline |
| `/model-insights` | Architecture comparison, confusion matrix, Grad-CAM gallery, TFLite benchmarks |
| `/model-card` | Renders `MODEL_CARD.md` |

### 4. Run the tests

```bash
pytest tests/ -v
```

18 unit tests cover motion detection, classification, and the stratified data split — all run against
synthetic fixtures, so they pass without the real dataset or trained weights present.

## Key results

*(Fill in after running `train.py` and `export_tflite.py` — pull straight from `experiments/results.json`.)*

| Metric | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| Test accuracy | — | — |
| Macro F1 | — | — |
| Inference latency (CPU) | — | — |
| Model size | — | — |

**Shipped architecture:** *(see `experiments/results.json → shipped_architecture.ship_reason`)*

**Edge deployment:** *(see `experiments/results.json → deployment_benchmark`)* — the Flask app serves predictions
via the full Keras model for development convenience; `models/species_classifier.tflite` is the artifact that
would actually ship to an edge camera.

## Known limitations

- Trained on curated web images, not real camera-trap footage — see `data/DATASET_CARD.md` (generated by
  `prepare.py`) for the full domain-gap caveat.
- ~60 images per class before splitting; per-class test metrics are indicative, not statistically tight.
- This is a prototype, not a validated production conservation tool — see `MODEL_CARD.md` → *Intended use*.

## Project layout

See the full repository structure and module-by-module rationale in the build spec this project was built from.
Source code lives in `src/wildeye/`, organized by concern: `data/`, `models/`, `evaluation/`, `deployment/`,
`detection/` — each independently testable, independently importable, and shared between the training notebook
and the running Flask app.

## License

Specify a license for your own use. The dataset's license is as published on its Kaggle listing — verify
before any commercial use.
