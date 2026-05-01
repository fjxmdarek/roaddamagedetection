"""Launch YOLOv7-tiny training on the prepared RDD2022 dataset.

This is a thin wrapper around the official YOLOv7 training script so that the
workflow stays similar to the course assignments: prepare the dataset, then run a
single training entry point.

E6792 Spring 2026
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_IMG_SIZE, YOLOV7_DIR, WEIGHTS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv7-tiny on RDD2022.")
    parser.add_argument("--yolov7-dir", required=True, help="Path to the official YOLOv7 repository.")
    parser.add_argument("--data-yaml", required=True, help="Path to the generated RDD2022 YAML file.")
    parser.add_argument("--weights", required=True, help="Path to pretrained yolov7-tiny weights.")
    parser.add_argument(
        "--cfg",
        default=None,
        help="Optional path to model config. Defaults to <yolov7-dir>/cfg/training/yolov7-tiny.yaml.",
    )
    parser.add_argument("--hyp", default=None, help="Optional hyperparameter YAML path.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size.")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Training image size.")
    parser.add_argument("--device", default="0", help="CUDA device id, for example 0, 0,1, or cpu.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--project", default="runs/train", help="YOLOv7 project output directory.")
    parser.add_argument("--name", default="rdd2022-yolov7-tiny", help="YOLOv7 run name.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing an existing run directory.")
    parser.add_argument("--resume", action="store_true", help="Resume the most recent run.")
    return parser.parse_args()


def resolve_existing_path(path_str: str, description: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    return path


def main() -> None:
    args = parse_args()

    yolov7_dir = resolve_existing_path(args.yolov7_dir, "YOLOv7 directory")
    data_yaml = resolve_existing_path(args.data_yaml, "Data YAML")
    weights = resolve_existing_path(args.weights, "Weights file")

    train_script = yolov7_dir / "train.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Could not find train.py inside YOLOv7 directory: {train_script}")

    if args.cfg is None:
        cfg = yolov7_dir / "cfg" / "training" / "yolov7-tiny.yaml"
    else:
        cfg = resolve_existing_path(args.cfg, "Model config")

    if not cfg.exists():
        raise FileNotFoundError(f"YOLOv7-tiny config not found: {cfg}")

    command = [
        sys.executable,
        str(train_script),
        "--workers",
        str(args.workers),
        "--device",
        str(args.device),
        "--batch-size",
        str(args.batch_size),
        "--data",
        str(data_yaml),
        "--img",
        str(args.img_size),
        str(args.img_size),
        "--cfg",
        str(cfg),
        "--weights",
        str(weights),
        "--name",
        str(args.name),
        "--epochs",
        str(args.epochs),
        "--project",
        str(args.project),
    ]

    if args.hyp is not None:
        hyp = resolve_existing_path(args.hyp, "Hyperparameter config")
        command.extend(["--hyp", str(hyp)])

    if args.exist_ok:
        command.append("--exist-ok")

    if args.resume:
        command.append("--resume")

    print("Launching YOLOv7 training command:")
    print(" ".join(command))
    subprocess.run(command, cwd=yolov7_dir, check=True)


if __name__ == "__main__":
    main()