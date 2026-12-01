"""Exercise dataset checks without downloading images or weights."""

from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.common import CLASSES, dataset_paths, ultralytics_data
from src.validate_dataset import audit, parse_annotation


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.yaml"
    config = {"path": "assets", "names": list(CLASSES), "nc": 4}
    for index, split in enumerate(("train", "val", "test")):
        base = tmp_path / "assets" / split
        (base / "images").mkdir(parents=True)
        (base / "labels").mkdir()
        config[split] = f"{split}/images"
        Image.new("RGB", (12, 12), (index, 0, 0)).save(base / "images/one.png")
        (base / "labels/one.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_yaml_is_relative_to_file(dataset: Path, monkeypatch) -> None:
    monkeypatch.chdir(dataset.parent / "assets")
    assert dataset_paths(dataset)["val"] == dataset.parent / "assets/val/images"
    with ultralytics_data(dataset) as normalized:
        assert yaml.safe_load(normalized.read_text())["path"] == str(
            dataset.parent / "assets"
        )
    assert not normalized.exists()


@pytest.mark.parametrize(
    "content", ["[broken", "[]", "names: [lale, Karanfil, cintemani, smbl]"]
)
def test_invalid_yaml(dataset: Path, content: str) -> None:
    dataset.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        dataset_paths(dataset)


@pytest.mark.parametrize(
    "row",
    [
        "5 0.5 0.5 0.2 0.2",
        "0 NaN 0.5 0.2 0.2",
        "0 0.5 0.5 0.0 0.2",
        "0 0.5 0.5 2 0.2",
        "0 0.1 0.1 0.2 0.2 0.3 0.3",
        "0 0.1 0.2 0.3 0.4 0.5",
    ],
)
def test_invalid_annotations(row: str) -> None:
    with pytest.raises(ValueError):
        parse_annotation(row)


def test_valid_annotations_and_out_of_frame_box() -> None:
    assert parse_annotation("0 0.5 0.5 0.2 0.2") == (0, "box", False)
    assert parse_annotation("1 0 0 0.5 0 0.5 0.5") == (1, "polygon", False)
    assert parse_annotation("2 0.1 0.5 0.4 0.2") == (2, "box", True)


def test_pairing_empty_files_and_corrupt_images(dataset: Path) -> None:
    paths = dataset_paths(dataset)
    (paths["train"].with_name("labels") / "one.txt").unlink()
    (paths["val"].with_name("labels") / "one.txt").write_text("", encoding="utf-8")
    (paths["test"] / "one.png").write_bytes(b"bad image")
    (paths["test"].with_name("labels") / "orphan.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    report = audit(dataset)
    assert report["splits"]["train"]["missing_labels"] == ["one.png"]
    assert report["splits"]["val"]["empty_labels"] == ["one.txt"]
    assert report["splits"]["test"]["unreadable_images"] == ["one.png"]
    assert report["splits"]["test"]["orphan_labels"] == ["orphan.txt"]


def test_duplicate_pixels_even_with_different_file_names(dataset: Path) -> None:
    paths = dataset_paths(dataset)
    (paths["test"] / "copy.png").write_bytes((paths["train"] / "one.png").read_bytes())
    report = audit(dataset)
    assert report["exact_cross_split"] == [["train/one.png", "test/copy.png"]]
    assert report["splits"]["train"]["objects"] == 1


def test_download_directives_are_rejected(dataset: Path) -> None:
    config = yaml.safe_load(dataset.read_text())
    config["download"] = "https://example.com/dataset.zip"
    dataset.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="download directives"):
        dataset_paths(dataset)


def test_flipped_image_is_a_near_cross_split_match(dataset: Path) -> None:
    paths = dataset_paths(dataset)
    image = Image.new("RGB", (12, 12), "red")
    image.paste("blue", (0, 0, 6, 12))
    image.save(paths["train"] / "one.png")
    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(paths["test"] / "one.png")
    report = audit(dataset)
    assert not report["exact_cross_split"]
    assert report["near_pixel_cross_split"] == [
        {"images": ["train/one.png", "test/one.png"], "mean_abs_rgb": 0.0},
    ]
