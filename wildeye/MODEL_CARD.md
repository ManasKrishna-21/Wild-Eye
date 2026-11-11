# Model Card — WildEye Species Classifier

*Not yet generated.*

This file is written automatically — with real numbers, not placeholders — by:

```bash
python -m src.wildeye.models.train              # trains + compares both architectures
python -m src.wildeye.deployment.export_tflite   # evaluation metrics, Grad-CAM gallery, TFLite benchmark
python -m src.wildeye.evaluation.model_card      # renders this file from experiments/results.json
```

See `src/wildeye/evaluation/model_card.py` for exactly what it reports: model details, intended use, training
data and class-imbalance handling, the architecture comparison, evaluation metrics (accuracy, macro-F1,
ROC-AUC, PR-AUC), the worst-performing classes, Grad-CAM explainability, the edge-deployment benchmark, and
ethical considerations / limitations — including the dataset's domain-gap caveat, stated plainly rather than
overselling real-world readiness.
