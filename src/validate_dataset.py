"""Audit TileVision image splits and YOLO annotations without editing files."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageChops, ImageOps, ImageStat

if __package__:
    from .common import CLASSES, DATA, IMAGE_SUFFIXES, dataset_paths
else:
    from common import CLASSES, DATA, IMAGE_SUFFIXES, dataset_paths


def parse_annotation(line: str) -> tuple[int, str, bool]:
    """Return class ID, geometry type and whether its extent leaves the image."""
    fields = line.split()
    if len(fields) < 5:
        raise ValueError("expected a class ID and box or polygon coordinates")
    try:
        class_id = int(fields[0])
        coords = [float(value) for value in fields[1:]]
    except ValueError as exc:
        raise ValueError("non-numeric class ID or coordinates") from exc
    if not 0 <= class_id < len(CLASSES):
        raise ValueError("class ID out of range")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in coords):
        raise ValueError("coordinates must be finite and in [0, 1]")
    if len(coords) == 4:
        x, y, width, height = coords
        if min(width, height) == 0:
            raise ValueError("box width and height must be positive")
        outside = (
            min(x - width / 2, y - height / 2) < -1e-6
            or max(x + width / 2, y + height / 2) > 1 + 1e-6
        )
        return class_id, "box", outside
    if len(coords) >= 6 and len(coords) % 2 == 0:
        points = list(zip(coords[::2], coords[1::2]))
        area = sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
        if abs(area) < 1e-12 or len(set(points)) < 3:
            raise ValueError("degenerate polygon")
        return class_id, "polygon", False
    raise ValueError("expected four box coordinates or at least three polygon vertices")


def audit(data: Path) -> dict:
    """List integrity issues, exact overlaps and possible source-image overlaps."""
    splits = dataset_paths(data)
    report = {"splits": {}, "issues": []}
    issues = report["issues"]
    pixels = defaultdict(list)
    sources = defaultdict(list)
    thumbnails: list[tuple[str, Image.Image, Image.Image]] = []
    for split, directory in splits.items():
        labels_dir = directory.with_name("labels")
        images = sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = sorted(p for p in labels_dir.glob("*.txt") if p.is_file())
        image_counts = Counter(p.stem for p in images)
        label_index = {p.stem: p for p in labels}
        counts: Counter = Counter()
        formats: Counter = Counter()
        summary = {
            "images": len(images),
            "label_files": len(labels),
            "missing_labels": [],
            "empty_labels": [],
            "orphan_labels": [],
            "unreadable_images": [],
        }
        report["splits"][split] = summary
        if not images:
            issues.append(f"{split}: no supported images")
        for stem, count in sorted(image_counts.items()):
            if count > 1:
                issues.append(
                    f"{split}/{stem}: multiple images share one label filename"
                )
        for image in images:
            ref = f"{split}/{image.name}"
            if image.stem not in label_index:
                summary["missing_labels"].append(image.name)
                issues.append(f"{ref}: missing annotation")
            if ".rf." in image.stem:
                sources[image.stem.split(".rf.", 1)[0].casefold()].append(ref)
            try:
                with Image.open(image) as original:
                    rgb = ImageOps.exif_transpose(original).convert("RGB")
                    key = (rgb.size, hashlib.sha256(rgb.tobytes()).hexdigest())
                    pixels[key].append(ref)
                    preview = rgb.resize((32, 32))
                    thumbnails.append((ref, preview, ImageOps.mirror(preview)))
            except (OSError, ValueError, Image.DecompressionBombError):
                summary["unreadable_images"].append(image.name)
                issues.append(f"{ref}: unreadable image")
        for label in labels:
            ref = f"{split}/{label.name}"
            paired = label.stem in image_counts
            if not paired:
                summary["orphan_labels"].append(label.name)
                issues.append(f"{ref}: no matching image")
            try:
                lines = label.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                issues.append(f"{ref}: unreadable annotation")
                continue
            if not any(line.strip() for line in lines):
                summary["empty_labels"].append(label.name)
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    class_id, geometry, outside = parse_annotation(line)
                except ValueError as exc:
                    issues.append(f"{ref}:{number}: {exc}")
                    continue
                if outside:
                    issues.append(f"{ref}:{number}: box crosses image boundary")
                if paired:
                    counts[class_id] += 1
                    formats[geometry] += 1
        summary["classes"] = {name: counts[i] for i, name in enumerate(CLASSES)}
        summary["objects"] = counts.total()
        summary["formats"] = dict(formats)
    report["exact_pixel_duplicates"] = [
        group for group in pixels.values() if len(group) > 1
    ]
    report["exact_cross_split"] = cross_split(pixels.values())
    report["source_name_cross_split"] = cross_split(sources.values())
    near = near_pixel_matches(thumbnails)
    report["near_pixel_matches"] = near
    report["near_pixel_cross_split"] = [
        pair for pair in near if cross_split([pair["images"]])
    ]
    return report


def cross_split(groups: Iterable[list[str]]) -> list[list[str]]:
    """Select groups with members in at least two splits."""
    return [
        group for group in groups if len({ref.split("/", 1)[0] for ref in group}) > 1
    ]


def near_pixel_matches(
    thumbnails: list[tuple[str, Image.Image, Image.Image]],
) -> list[dict]:
    """Flag similar 32×32 image pairs, including horizontal mirrors."""
    matches = []
    for (first, image, _), (second, other, mirrored) in combinations(thumbnails, 2):
        distance = min(
            sum(ImageStat.Stat(ImageChops.difference(image, variant)).mean) / 3
            for variant in (other, mirrored)
        )
        if distance < 10:
            matches.append(
                {"images": [first, second], "mean_abs_rgb": round(distance, 3)}
            )
    return matches


def main() -> None:
    """Print an audit report and return a nonzero code for observed defects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    try:
        report = audit(args.data)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Dataset error: {exc}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if (
        report["issues"]
        or report["exact_cross_split"]
        or report["source_name_cross_split"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
