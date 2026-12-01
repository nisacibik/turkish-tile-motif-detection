"""Run the trained detector on a local image or folder."""

import argparse
from pathlib import Path

if __package__:
    from .common import (
        IMAGE_SUFFIXES,
        MODELS,
        ROOT,
        existing_file,
        positive,
        probability,
    )
else:
    from common import (
        IMAGE_SUFFIXES,
        MODELS,
        ROOT,
        existing_file,
        positive,
        probability,
    )


def main() -> None:
    """Save annotated images and report the actual output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "examples/inputs/ornek6.jpg"
    )
    parser.add_argument("--model", type=Path, default=MODELS / "best.pt")
    parser.add_argument("--conf", type=probability, default=0.25)
    parser.add_argument("--iou", type=probability, default=0.7)
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--device", help="Ultralytics device, e.g. cpu, mps, or 0")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/predict")
    args = parser.parse_args()
    try:
        weights = existing_file(args.model, "Model")
        source = args.source.expanduser().resolve()
        candidates = source.iterdir() if source.is_dir() else [source]
        images = sorted(
            path
            for path in candidates
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"No supported images found at: {source}")
        if len({path.name.casefold() for path in images}) != len(images):
            raise ValueError("Image names must be unique irrespective of case.")
        output = args.output.expanduser().resolve()
        if output.exists() and not output.is_dir():
            raise ValueError(f"Output must be a directory: {output}")
        from ultralytics import YOLO

        results = YOLO(weights).predict(
            [str(path) for path in images],
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            project=str(output.parent),
            name=output.name,
            save=True,
            exist_ok=False,
            stream=True,
        )
        save_dir = None
        for result in results:
            print(f"{Path(result.path).name}: {len(result.boxes)} detections")
            save_dir = result.save_dir
        if save_dir is None:
            raise ValueError(f"No images could be read at: {source}")
        print(f"Output directory: {save_dir}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Prediction error: {exc}\n")


if __name__ == "__main__":
    main()
