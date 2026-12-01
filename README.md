# Turkish Tile Motif Detection Using YOLOv8

TileVision is a Python toolkit for detecting traditional Turkish ceramic tile motifs with YOLOv8. It includes command-line tools for prediction, training, evaluation and dataset auditing.

| Class ID | Checkpoint label | English |
| ---: | --- | --- |
| 0 | Karanfil | Carnation |
| 1 | cintemani | Chintamani |
| 2 | lale | Tulip |
| 3 | smbl | Hyacinth |

## Installation

Use Python 3.12. Create and activate a virtual environment, then install the dependencies. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=26.2" "setuptools>=84.1"
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" "torchvision==0.29.2"
python -m pip install -r requirements.txt
python -m pip check
```

The CPU wheel command targets Linux and Windows. On supported Apple Silicon systems, install from `requirements.txt` directly. For GPU builds, use compatible PyTorch and torchvision wheels. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Local assets

Supply images, labels and checkpoints you are authorized to use. Keep them in ignored directories such as `local-assets/`. Checkpoints can deserialize Python objects. Load weights from trusted sources only.

Copy `dataset.example.yaml` into the root of your local dataset. Each split should have sibling `images/` and `labels/` directories. Use the class IDs in the table above. Prediction and evaluation require a compatible trained detector. For training, supply compatible YOLOv8 starting weights.

```sh
python src/validate_dataset.py --data local-assets/data.yaml
python src/predict.py --model local-assets/best.pt --source local-assets/images --device cpu
python src/evaluate.py --data local-assets/data.yaml --model local-assets/best.pt --split val
python src/evaluate.py --data local-assets/data.yaml --model local-assets/best.pt --split test
python src/train.py --data local-assets/data.yaml --model local-assets/yolov8n.pt --epochs 50
```

The dataset audit reports missing or empty labels, invalid geometry, unreadable images and possible cross-split duplicates. Evaluation writes per-class metrics and confusion matrices under separate split directories. Generated runs are ignored by Git.

## Checks

```sh
python -m pip install -r requirements-dev.txt
python -m compileall -q src tests
ruff check src tests
python -m pytest -q
```

CI runs these checks without downloading the dataset or model weights. Linux CPU was used for local verification.

## License

The TileVision source code is licensed under the GNU Affero General Public License, version 3 only (AGPL-3.0-only). See [LICENSE](LICENSE) for the full text.

This source distribution excludes the original repository history, datasets, weights, images and evaluation artifacts. Third-party dependencies and any assets you supply are governed by their respective terms. [Ultralytics licensing](https://www.ultralytics.com/license)
