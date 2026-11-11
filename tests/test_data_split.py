"""Unit tests for the stratified split and class-weight computation.

Uses placeholder (empty) files rather than real images -- stratified_split
only lists and copies files by name, it never opens them, so this exercises
the real split logic without needing actual image data or network access.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.wildeye.data.prepare import (
    DatasetError,
    compute_class_weights,
    list_classes,
    stratified_split,
)


def _make_fake_class_root(tmp_path: Path, class_image_counts: dict[str, int]) -> Path:
    """Build a tmp directory of per-class subfolders with N placeholder .jpg files each."""
    class_root = tmp_path / "raw_classes"
    for species, count in class_image_counts.items():
        species_dir = class_root / species
        species_dir.mkdir(parents=True)
        for i in range(count):
            (species_dir / f"img_{i:03d}.jpg").write_bytes(b"")
    return class_root


def test_stratified_split_no_empty_class_in_any_split(tmp_path):
    class_root = _make_fake_class_root(
        tmp_path, {"cat": 20, "dog": 20, "rare_species": 10}
    )
    output_root = tmp_path / "split_output"

    summary = stratified_split(class_root, output_root=output_root)

    for split_name in ("train", "val", "test"):
        for species in ("cat", "dog", "rare_species"):
            assert summary[split_name].get(species, 0) > 0, (
                f"class '{species}' has zero images in split '{split_name}'"
            )


def test_stratified_split_proportions_within_tolerance(tmp_path):
    class_root = _make_fake_class_root(tmp_path, {"cat": 100})
    output_root = tmp_path / "split_output"

    summary = stratified_split(class_root, output_root=output_root)
    total = sum(summary[s]["cat"] for s in ("train", "val", "test"))

    train_frac = summary["train"]["cat"] / total
    val_frac = summary["val"]["cat"] / total
    test_frac = summary["test"]["cat"] / total

    assert train_frac == pytest.approx(0.70, abs=0.03)
    assert val_frac == pytest.approx(0.15, abs=0.03)
    assert test_frac == pytest.approx(0.15, abs=0.03)


def test_stratified_split_raises_on_class_too_small_for_ratios(tmp_path):
    # A single image cannot be split three ways without leaving some split empty.
    class_root = _make_fake_class_root(tmp_path, {"cat": 1})
    output_root = tmp_path / "split_output"

    with pytest.raises(DatasetError):
        stratified_split(class_root, output_root=output_root)


def test_stratified_split_writes_every_file_exactly_once(tmp_path):
    class_root = _make_fake_class_root(tmp_path, {"dog": 30})
    output_root = tmp_path / "split_output"

    summary = stratified_split(class_root, output_root=output_root)
    total_written = sum(summary[s]["dog"] for s in ("train", "val", "test"))
    assert total_written == 30  # every source image accounted for, none duplicated


def test_list_classes_returns_sorted_names(tmp_path):
    class_root = _make_fake_class_root(tmp_path, {"zebra": 5, "antelope": 5, "bison": 5})
    assert list_classes(class_root) == ["antelope", "bison", "zebra"]


def test_list_classes_raises_on_empty_root(tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(DatasetError):
        list_classes(empty_root)


def test_compute_class_weights_balanced_for_equal_classes(tmp_path):
    train_dir = tmp_path / "train"
    for species in ("cat", "dog"):
        (train_dir / species).mkdir(parents=True)
        for i in range(10):
            (train_dir / species / f"img_{i}.jpg").write_bytes(b"")

    weights = compute_class_weights(train_dir, ["cat", "dog"])
    assert weights[0] == pytest.approx(weights[1])


def test_compute_class_weights_favors_rare_class(tmp_path):
    train_dir = tmp_path / "train"
    counts = {"common": 90, "rare": 10}
    for species, count in counts.items():
        (train_dir / species).mkdir(parents=True)
        for i in range(count):
            (train_dir / species / f"img_{i}.jpg").write_bytes(b"")

    weights = compute_class_weights(train_dir, ["common", "rare"])
    # "rare" is index 1 -- the less frequent class must get the larger weight.
    assert weights[1] > weights[0]
