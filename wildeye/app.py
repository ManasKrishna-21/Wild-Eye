"""WildEye Flask application.

Loads the trained classifier once at import time (not per-request -- see
``src.wildeye.detection.classifier.load_classifier``'s docstring for why),
then serves:

    /                   dashboard: detection stats and charts
    /live               webcam capture-and-classify page
    /api/classify_frame POST endpoint the live-capture page calls
    /upload             video upload -> motion detection + classification
    /model-insights     architecture comparison, confusion matrix, Grad-CAM, TFLite benchmarks
    /model-card         renders MODEL_CARD.md as HTML

Run with ``python app.py``.
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import datetime, timezone

import cv2
import markdown
import numpy as np
from flask import Flask, jsonify, render_template, request

from config import CONFIG
from src.wildeye.detection.classifier import ClassifierLoadError, classify_crop, load_classifier
from src.wildeye.detection.logger import init_log, load_log, log_detection
from src.wildeye.detection.motion import create_motion_detector, crop_box, detect_motion, largest_box

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CONFIG.paths.ensure_all()
init_log()

try:
    classifier, class_names = load_classifier()
    MODEL_READY = True
except ClassifierLoadError as exc:
    logger.warning("No trained model available yet: %s", exc)
    classifier, class_names = None, []
    MODEL_READY = False


def _load_experiment_results() -> dict:
    """Load experiments/results.json, or an empty dict if training hasn't run yet."""
    if CONFIG.paths.results_json.exists():
        return json.loads(CONFIG.paths.results_json.read_text(encoding="utf-8"))
    return {}


@app.route("/")
def dashboard():
    """Detection dashboard: species frequency, time series, source breakdown."""
    df = load_log()

    if len(df) == 0:
        return render_template("dashboard.html", has_data=False, model_ready=MODEL_READY)

    species_counts = df["species"].value_counts().to_dict()
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    daily_counts = df.groupby("date").size().to_dict()
    source_counts = df["source"].value_counts().to_dict()

    return render_template(
        "dashboard.html",
        has_data=True,
        model_ready=MODEL_READY,
        total_detections=len(df),
        unique_species=int(df["species"].nunique()),
        avg_confidence=round(float(df["confidence"].mean()) * 100, 1),
        species_labels=list(species_counts.keys()),
        species_values=list(species_counts.values()),
        daily_labels=list(daily_counts.keys()),
        daily_values=list(daily_counts.values()),
        source_labels=list(source_counts.keys()),
        source_values=list(source_counts.values()),
    )


@app.route("/live")
def live_capture():
    """Webcam capture page (click-to-capture)."""
    return render_template("live_capture.html", model_ready=MODEL_READY)


@app.route("/api/classify_frame", methods=["POST"])
def classify_frame():
    """Classify one base64-encoded JPEG frame sent from the live-capture page."""
    if not MODEL_READY:
        return jsonify({"error": "No trained model available. Run training first."}), 503

    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    if not image_data or "," not in image_data:
        return jsonify({"error": "Missing or malformed 'image' field."}), 400

    try:
        _, encoded = image_data.split(",", 1)
        binary = base64.b64decode(encoded)
        img_array = np.frombuffer(binary, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("cv2.imdecode returned None -- not a valid image.")
    except Exception as exc:  # noqa: BLE001 - user-supplied input, report back rather than 500
        logger.exception("Failed to decode uploaded frame")
        return jsonify({"error": f"Could not decode image: {exc}"}), 400

    species, confidence = classify_crop(frame, classifier, class_names)
    result = {"species": species, "confidence": round(confidence, 3), "logged": False}

    if confidence >= CONFIG.detection.confidence_threshold:
        filename = f"webcam_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = CONFIG.paths.webcam_captures_dir / filename
        cv2.imwrite(str(save_path), frame)
        log_detection(species, confidence, "live_webcam", str(save_path))
        result["logged"] = True

    return jsonify(result)


@app.route("/upload", methods=["GET", "POST"])
def upload_video():
    """Video upload: runs motion detection + classification across the clip."""
    if request.method == "GET":
        return render_template("upload_video.html", model_ready=MODEL_READY)

    if not MODEL_READY:
        return render_template(
            "upload_video.html", model_ready=MODEL_READY,
            error="No trained model available. Run training first.",
        )

    video_file = request.files.get("video")
    if not video_file or video_file.filename == "":
        return render_template("upload_video.html", model_ready=MODEL_READY, error="No file selected.")

    save_path = CONFIG.paths.test_clips_dir / video_file.filename
    video_file.save(save_path)

    cap = cv2.VideoCapture(str(save_path))
    bg_subtractor = create_motion_detector()
    detections: list[dict] = []

    frame_idx = 0
    frames_since_last_log = CONFIG.detection.log_every_n_frames

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            boxes, _ = detect_motion(frame, bg_subtractor)
            box = largest_box(boxes)

            if box is not None and frames_since_last_log >= CONFIG.detection.log_every_n_frames:
                crop = crop_box(frame, box)
                if crop.size > 0:
                    species, confidence = classify_crop(crop, classifier, class_names)
                    if confidence >= CONFIG.detection.confidence_threshold:
                        log_detection(species, confidence, video_file.filename)
                        detections.append(
                            {"frame": frame_idx, "species": species, "confidence": round(confidence, 3)}
                        )
                        frames_since_last_log = 0

            frames_since_last_log += 1
    finally:
        cap.release()

    return render_template(
        "upload_video.html", model_ready=MODEL_READY, results=detections, filename=video_file.filename
    )


@app.route("/model-insights")
def model_insights():
    """Architecture comparison, evaluation metrics, Grad-CAM gallery, TFLite benchmarks."""
    results = _load_experiment_results()

    gradcam_manifest = []
    manifest_path = CONFIG.paths.gradcam_samples_dir / "gradcam_manifest.json"
    if manifest_path.exists():
        gradcam_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return render_template(
        "model_insights.html",
        has_results=bool(results),
        architecture_comparison=results.get("architecture_comparison", []),
        shipped_architecture=results.get("shipped_architecture", {}),
        evaluation=results.get("evaluation", {}),
        deployment_benchmark=results.get("deployment_benchmark", []),
        deployment_shipped=results.get("deployment_shipped", {}),
        gradcam_manifest=gradcam_manifest,
    )


@app.route("/model-card")
def model_card():
    """Render MODEL_CARD.md as HTML."""
    if not CONFIG.paths.model_card_md.exists():
        return render_template("model_card.html", content_html=None)

    raw_markdown = CONFIG.paths.model_card_md.read_text(encoding="utf-8")
    content_html = markdown.markdown(raw_markdown, extensions=["tables", "fenced_code"])
    return render_template("model_card.html", content_html=content_html)


if __name__ == "__main__":
    app.run(host=CONFIG.app.host, port=CONFIG.app.port, debug=CONFIG.app.debug)
