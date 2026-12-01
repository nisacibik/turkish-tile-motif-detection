"""Evaluate a trained model on a selected labeled split."""

import argparse
import json
from pathlib import Path

if __package__:
    from .common import (
        CLASSES,
        DATA,
        MODELS,
        ROOT,
        existing_file,
        positive,
        ultralytics_data,
    )
else:
    from common import (
        CLASSES,
        DATA,
        MODELS,
        ROOT,
        existing_file,
        positive,
        ultralytics_data,
    )


def main() -> None:
    """Save detection metrics and confusion matrices for one split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=MODELS / "best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--batch", type=positive, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluate")
    args = parser.parse_args()
    try:
        weights = existing_file(args.model, "Model")
        data = existing_file(args.data, "Dataset YAML")
        from ultralytics import YOLO

        model = YOLO(weights)
        if tuple(model.names.values()) != CLASSES:
            raise ValueError(
                "Checkpoint classes do not match the TileVision class IDs."
            )
        with ultralytics_data(data) as runtime_data:
            metrics = model.val(
                data=str(runtime_data),
                split=args.split,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=0,
                plots=True,
                project=str(args.output.expanduser().resolve()),
                name=args.split,
                exist_ok=False,
            )
        box = metrics.box
        report = {
            "split": args.split,
            "model": weights.name,
            "imgsz": args.imgsz,
            "overall": {
                "precision": box.mp,
                "recall": box.mr,
                "map50": box.map50,
                "map50_95": box.map,
            },
            "classes": {},
        }
        for index, class_id in enumerate(box.ap_class_index):
            p, r, ap50, ap = box.class_result(index)
            report["classes"][model.names[int(class_id)]] = {
                "precision": float(p),
                "recall": float(r),
                "map50": float(ap50),
                "map50_95": float(ap),
            }
        metric_path = Path(metrics.save_dir) / "metrics.json"
        metric_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Metrics and confusion matrices: {metric_path.parent}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation error: {exc}\n")


if __name__ == "__main__":
    main()
