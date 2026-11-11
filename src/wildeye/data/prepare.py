"""Dataset download, stratified splitting and class-weight computation.

The Animal Image Dataset (90 classes, ~60 images/class) is small and
unbalanced. Every function here exists because of that one fact: a naive
random split can leave a class with zero test images, and a naive "just
train on it" approach lets the majority classes dominate the loss. Both
failure modes are guarded against explicitly, not left to chance.
"""

from __future__ import annotations

import logging
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import CONFIG

logger = logging.getLogger(__name__)


class DatasetError(RuntimeError):
    """Raised when the dataset is missing, malformed, or fails validation."""


def download_dataset(destination: Path | None = None) -> Path:
    """Download and extract the Kaggle Animal Image Dataset.

    Requires Kaggle API credentials to be available, in any one of the
    formats the ``kaggle`` package (>=1.8) accepts, tried in this order:

    1. A new-style access token -- either the ``KAGGLE_API_TOKEN``
       environment variable, or a token saved to ``~/.kaggle/access_token``.
    2. A legacy API key -- either a ``~/.kaggle/kaggle.json`` file, or the
       ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment variables.

    Args:
        destination: Directory to download and extract into. Defaults to
            ``config.CONFIG.paths.data_dir``.

    Returns:
        Path to the directory containing one subfolder per species.

    Raises:
        DatasetError: If the Kaggle API is not authenticated, or the
            expected class-folder layout is not found after extraction.
    """
    destination = destination or CONFIG.paths.data_dir
    destination.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi

    # kaggle>=1.8's `authenticate()` prints a help block and calls
    # `exit(1)` (-> SystemExit) on missing/invalid credentials, rather than
    # raising OSError the way the older 1.6.x client did -- catch both so
    # this stays robust across kaggle package versions.
    api = KaggleApi()
    try:
        api.authenticate()
    except (SystemExit, OSError, Exception) as exc:  # noqa: BLE001
        raise DatasetError(
            "Kaggle API credentials not found or invalid. Provide one of: "
            "(a) an access token, via the KAGGLE_API_TOKEN environment "
            "variable or saved to ~/.kaggle/access_token, generated at "
            "https://www.kaggle.com/settings/api; or (b) a legacy API key, "
            "via a ~/.kaggle/kaggle.json file or the KAGGLE_USERNAME / "
            "KAGGLE_KEY environment variables. Then retry."
        ) from exc

    logger.info("Downloading dataset %s ...", CONFIG.data.kaggle_dataset_slug)
    api.dataset_download_files(
        CONFIG.data.kaggle_dataset_slug, path=str(destination), unzip=False
    )

    zip_candidates = list(destination.glob("*.zip"))
    if not zip_candidates:
        raise DatasetError(f"No zip file found in {destination} after download.")

    with zipfile.ZipFile(zip_candidates[0], "r") as zf:
        zf.extractall(destination)

    return find_class_root(destination)


def find_class_root(search_root: Path) -> Path:
    """Locate the directory whose immediate children are per-species folders.

    Kaggle archives are not always flat -- this dataset in particular
    extracts one level deeper than the zip root. Rather than hardcoding
    that nesting, we walk the tree and pick the first directory whose
    children are all directories with no loose files alongside them.

    Args:
        search_root: Directory to search under.

    Returns:
        Path to the directory containing one subfolder per class.

    Raises:
        DatasetError: If no such directory is found.
    """
    for root, dirs, files in os.walk(search_root):
        root_path = Path(root)
        if dirs and not files:
            # Heuristic: at least a handful of subfolders, each non-empty.
            sample = dirs[0]
            if any((root_path / sample).iterdir()):
                return root_path
    raise DatasetError(
        f"Could not locate a class-folder layout under {search_root}. "
        "Expected a directory containing one subfolder per species."
    )


def list_classes(class_root: Path) -> list[str]:
    """Return sorted species folder names under ``class_root``."""
    classes = sorted(p.name for p in class_root.iterdir() if p.is_dir())
    if not classes:
        raise DatasetError(f"No class folders found under {class_root}")
    return classes


def stratified_split(
    class_root: Path,
    output_root: Path | None = None,
    classes: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Split every class's images into train/val/test, copying files.

    Uses a two-step stratified ``train_test_split`` (train vs. temp, then
    temp split again into val/test) so every class is represented
    proportionally in all three splits -- critical with only ~60 images
    per class, where a naive split could leave a class entirely out of
    the test set.

    Args:
        class_root: Directory containing one subfolder per species.
        output_root: Where to write ``train/``, ``val/``, ``test/``
            subfolders. Defaults to ``config.CONFIG.paths.dataset_split_dir``.
        classes: Optional explicit class list; defaults to every subfolder
            under ``class_root``.

    Returns:
        A mapping ``{split_name: {class_name: image_count}}`` summarizing
        the result.

    Raises:
        DatasetError: If any class ends up with zero images in any split.
    """
    output_root = output_root or CONFIG.paths.dataset_split_dir
    classes = classes or list_classes(class_root)
    ratios = CONFIG.data

    summary: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

    for species in classes:
        src_folder = class_root / species
        images = sorted(p.name for p in src_folder.iterdir() if p.is_file())
        if not images:
            raise DatasetError(f"Class '{species}' has zero images in {src_folder}")
        if len(images) < 3:
            raise DatasetError(
                f"Class '{species}' has only {len(images)} image(s) in {src_folder} -- "
                "at least 3 are needed to populate train/val/test with the configured "
                f"{ratios.train_ratio:.0%}/{ratios.val_ratio:.0%}/{ratios.test_ratio:.0%} ratios. "
                "Widen the ratios, drop this class, or add more images."
            )

        try:
            train_imgs, temp_imgs = train_test_split(
                images,
                train_size=ratios.train_ratio,
                random_state=ratios.random_seed,
            )
            val_fraction_of_temp = ratios.val_ratio / (ratios.val_ratio + ratios.test_ratio)
            val_imgs, test_imgs = train_test_split(
                temp_imgs,
                train_size=val_fraction_of_temp,
                random_state=ratios.random_seed,
            )
        except ValueError as exc:
            raise DatasetError(
                f"Class '{species}' ({len(images)} images) is too small for the "
                f"configured split ratios: {exc}"
            ) from exc

        splits = {"train": train_imgs, "val": val_imgs, "test": test_imgs}
        for split_name, split_images in splits.items():
            if not split_images:
                raise DatasetError(
                    f"Class '{species}' has zero images in the '{split_name}' "
                    "split. The dataset is too small for the configured "
                    "split ratios -- widen the ratios or drop this class."
                )
            dest_folder = output_root / split_name / species
            dest_folder.mkdir(parents=True, exist_ok=True)
            for image_name in split_images:
                shutil.copy(src_folder / image_name, dest_folder / image_name)
            summary[split_name][species] = len(split_images)

    logger.info(
        "Split complete: %d classes, %d train / %d val / %d test images",
        len(classes),
        sum(summary["train"].values()),
        sum(summary["val"].values()),
        sum(summary["test"].values()),
    )
    return summary


def compute_class_weights(train_dir: Path, classes: list[str]) -> dict[int, float]:
    """Compute balanced class weights from the training split's image counts.

    This is the chosen imbalance-handling strategy (see MODEL_CARD.md):
    ``sklearn``'s 'balanced' heuristic weights each class inversely
    proportional to its frequency, so rarer species contribute
    proportionally more to the loss during training, without discarding
    or duplicating any images.

    Args:
        train_dir: The ``dataset_split/train`` directory.
        classes: Class names in the exact order used by the label index
            (i.e. ``tf.keras.utils.image_dataset_from_directory``'s
            alphabetical ordering).

    Returns:
        A mapping from integer class index to its weight, ready to pass
        as ``model.fit(..., class_weight=...)``.
    """
    labels: list[int] = []
    for class_idx, species in enumerate(classes):
        class_dir = train_dir / species
        count = len(list(class_dir.iterdir())) if class_dir.exists() else 0
        labels.extend([class_idx] * count)

    if not labels:
        raise DatasetError(f"No training images found under {train_dir}")

    unique_classes = np.arange(len(classes))
    weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=np.array(labels)
    )
    return {int(i): float(w) for i, w in zip(unique_classes, weights)}


def write_dataset_card(classes: list[str], summary: dict[str, dict[str, int]]) -> None:
    """Write data/DATASET_CARD.md documenting the dataset's known limitations."""
    total_images = sum(sum(split.values()) for split in summary.values())
    min_class_count = min(
        sum(summary[split].get(c, 0) for split in summary) for c in classes
    )
    max_class_count = max(
        sum(summary[split].get(c, 0) for split in summary) for c in classes
    )

    content = f"""# Dataset Card -- Animal Image Dataset (90 Different Animals)

**Source:** Kaggle, `{CONFIG.data.kaggle_dataset_slug}`
**License:** As published by the dataset's Kaggle listing; verify before any
commercial use.
**Classes:** {len(classes)}
**Total images (all splits):** {total_images}
**Images per class:** {min_class_count}-{max_class_count}
**Split:** {CONFIG.data.train_ratio:.0%} train / {CONFIG.data.val_ratio:.0%} val / \
{CONFIG.data.test_ratio:.0%} test, stratified per class, seed={CONFIG.data.random_seed}

## Known limitations

- **Small per-class sample size.** With roughly 60 images per class before
  splitting, each class's test set is on the order of 9 images. Per-class
  metrics (Section 6 of the build spec) should be read as indicative, not
  statistically tight.
- **Uncontrolled image sources.** Images were curated from general web
  sources, not captured by camera traps. Lighting, framing, resolution and
  background vary by photographer, not by any deliberate experimental
  design.
- **Domain gap vs. real deployment footage.** This is the most important
  caveat: a model trained on these curated images has not seen motion-blurred,
  infrared, or partially-occluded camera-trap frames of the kind the live
  detection pipeline (Section 4, main build spec) will actually process in
  the field. Treat test-set accuracy on this dataset as an upper bound on
  real-world performance, not an estimate of it.
"""
    CONFIG.paths.dataset_card_md.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.paths.dataset_card_md.write_text(content, encoding="utf-8")
    logger.info("Wrote dataset card to %s", CONFIG.paths.dataset_card_md)


def prepare_dataset() -> tuple[list[str], dict[str, dict[str, int]], dict[int, float]]:
    """End-to-end entry point: download (if needed), split, weight, document.

    Returns:
        A tuple of (class_names, split_summary, class_weights).
    """
    CONFIG.paths.ensure_all()

    existing_split = CONFIG.paths.dataset_split_dir / "train"
    if existing_split.exists() and any(existing_split.iterdir()):
        logger.info("Found existing split at %s -- skipping download.", existing_split)
        classes = list_classes(existing_split)
        summary = {
            split: {
                species: len(list((CONFIG.paths.dataset_split_dir / split / species).iterdir()))
                for species in classes
            }
            for split in ("train", "val", "test")
        }
    else:
        class_root = download_dataset()
        # The Kaggle zip wraps the species folders in an extra folder
        # (data/animals/animals/<species>). Descend until we reach them.
        while True:
            subdirs = [d for d in class_root.iterdir() if d.is_dir()]
            if len(subdirs) == 1:
                class_root = subdirs[0]
            else:
                break
        classes = list_classes(class_root)
        summary = stratified_split(class_root, classes=classes)

    class_weights = compute_class_weights(CONFIG.paths.dataset_split_dir / "train", classes)
    write_dataset_card(classes, summary)
    return classes, summary, class_weights


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare_dataset()
