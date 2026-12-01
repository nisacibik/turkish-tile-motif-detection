"""Verify early failures and command-line help."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["train", "predict", "evaluate", "validate_dataset"])
def test_help_from_another_working_directory(script: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / f"src/{script}.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in result.stdout


@pytest.mark.parametrize(
    ("script", "arguments", "message"),
    [
        ("predict", ["--model", "missing.pt"], "Model file not found"),
        (
            "predict",
            ["--model", "model.pt", "--source", "missing.jpg"],
            "No supported images",
        ),
        ("predict", ["--conf", "nan"], "must be between 0 and 1"),
        ("train", ["--epochs", "0"], "must be greater than zero"),
        ("train", ["--workers", "-1"], "must be zero or greater"),
        (
            "train",
            ["--model", "model.pt", "--data", "missing.yaml"],
            "Dataset YAML file not found",
        ),
        ("evaluate", ["--split", "train"], "invalid choice"),
        ("evaluate", ["--model", "missing.pt"], "Model file not found"),
        ("validate_dataset", ["--data", "missing.yaml"], "Dataset YAML file not found"),
    ],
)
def test_invalid_cli_input(
    script: str,
    arguments: list[str],
    message: str,
    tmp_path: Path,
) -> None:
    (tmp_path / "model.pt").touch()
    result = subprocess.run(
        [sys.executable, str(ROOT / f"src/{script}.py"), *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr
