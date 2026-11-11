"""Detection logging: a timestamped CSV of every sighting the system records."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import CONFIG

logger = logging.getLogger(__name__)

LOG_COLUMNS = ["timestamp", "species", "confidence", "source", "image_path"]


def init_log(log_path: Path | None = None) -> None:
    """Create the detection log CSV with headers, if it does not already exist."""
    log_path = log_path or CONFIG.paths.detection_log_csv
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(log_path, index=False)
        logger.info("Initialized detection log at %s", log_path)


def log_detection(
    species: str,
    confidence: float,
    source: str,
    image_path: str = "",
    log_path: Path | None = None,
) -> None:
    """Append one detection event to the log.

    Args:
        species: Predicted species name.
        confidence: Model confidence, in ``[0, 1]``.
        source: Where the detection came from -- ``"live_webcam"`` or the
            uploaded video's filename.
        image_path: Path to a saved crop image, if any (empty string if
            none was saved).
        log_path: Defaults to ``config.CONFIG.paths.detection_log_csv``.
    """
    log_path = log_path or CONFIG.paths.detection_log_csv
    init_log(log_path)

    entry = pd.DataFrame(
        [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "species": species,
                "confidence": confidence,
                "source": source,
                "image_path": image_path,
            }
        ]
    )
    entry.to_csv(log_path, mode="a", header=False, index=False)


def load_log(log_path: Path | None = None) -> pd.DataFrame:
    """Load the detection log, returning an empty (correctly-shaped) frame if none exists yet."""
    log_path = log_path or CONFIG.paths.detection_log_csv
    if not log_path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    df = pd.read_csv(log_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df
