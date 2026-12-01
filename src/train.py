"""Train a YOLOv8 detector with the TileVision dataset."""

import argparse
from pathlib import Path

if __package__:
    from .common import (
        DATA,
        MODELS,
        ROOT,
        existing_file,
        nonnegative,
        positive,
        ultralytics_data,
    )
else:
    from common import (
        DATA,
        MODELS,
        ROOT,
        existing_file,
        nonnegative,
        positive,
        ultralytics_data,
    )


def main() -> None:
    """Validate inputs and start a new training run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=MODELS / "yolov8n.pt")
    parser.add_argument("--epochs", type=positive, default=50)
    parser.add_argument("--batch", type=positive, default=8)
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--device", help="Ultralytics device, e.g. cpu, mps, or 0")
    parser.add_argument("--workers", type=nonnegative, default=8)
    parser.add_argument("--seed", type=nonnegative, default=0)
    parser.add_argument("--project", type=Path, default=ROOT / "outputs/train")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()
    try:
        weights = existing_file(args.model, "Model")
        data = existing_file(args.data, "Dataset YAML")
        if args.name in ("", ".", "..") or Path(args.name).name != args.name:
            raise ValueError("--name must be a single directory name.")
        from ultralytics import YOLO

        with ultralytics_data(data) as runtime_data:
            YOLO(weights).train(
                data=str(runtime_data),
                epochs=args.epochs,
                batch=args.batch,
                imgsz=args.imgsz,
                device=args.device,
                workers=args.workers,
                seed=args.seed,
                project=str(args.project.expanduser().resolve()),
                name=args.name,
                exist_ok=False,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Training error: {exc}\n")


if __name__ == "__main__":
    main()
