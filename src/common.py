"""Shared CLI validation and project paths."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/cini/data.yaml"
MODELS = ROOT / "models"
CLASSES = ("Karanfil", "cintemani", "lale", "smbl")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def existing_file(path: Path, description: str) -> Path:
    """Resolve a required file or raise an actionable error."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{description} file not found: {path}")
    return path


def read_dataset(path: Path) -> dict:
    """Read and validate the dataset mapping and model class order."""
    path = existing_file(path, "Dataset YAML")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid dataset YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping.")  # noqa: TRY004
    if "download" in config:
        raise ValueError(
            "Dataset YAML must reference local files and omit download directives."
        )
    names = config.get("names")
    if isinstance(names, dict) and len(names) == len(CLASSES):
        names = [names.get(i, names.get(str(i))) for i in range(len(CLASSES))]
    if names != list(CLASSES) or config.get("nc", len(CLASSES)) != len(CLASSES):
        raise ValueError(f"Expected class IDs 0–3 in this order: {', '.join(CLASSES)}")
    return config


def dataset_paths(path: Path) -> dict[str, Path]:
    """Resolve TileVision's split directories relative to its YAML file."""
    path = existing_file(path, "Dataset YAML")
    config = read_dataset(path)
    root = config.get("path", ".")
    if not isinstance(root, str):
        raise ValueError("Dataset path must be a directory name.")  # noqa: TRY004
    splits = {}
    for split in ("train", "val", "test"):
        entry = config.get(split)
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"Dataset YAML requires an image directory for {split}.")
        images = (path.parent / root / entry).resolve()
        if not images.is_dir() or images.name != "images":
            raise ValueError(
                f"{split} image directory not found or not named images: {images}"
            )
        splits[split] = images
    return splits


@contextmanager
def ultralytics_data(path: Path) -> Iterator[Path]:
    """Pass a relative custom dataset root to Ultralytics as an absolute path."""
    path = existing_file(path, "Dataset YAML")
    dataset_paths(path)
    config = read_dataset(path)
    root = config.get("path")
    if not root or Path(root).is_absolute():
        yield path
        return
    config["path"] = str((path.parent / root).resolve())
    with TemporaryDirectory(prefix="tilevision-data-") as directory:
        normalized = Path(directory) / path.name
        normalized.write_text(yaml.safe_dump(config), encoding="utf-8")
        yield normalized


def positive(value: str) -> int:
    """Parse an integer greater than zero."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def nonnegative(value: str) -> int:
    """Parse an integer greater than or equal to zero."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def probability(value: str) -> float:
    """Parse a finite number in the inclusive range 0–1."""
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number
