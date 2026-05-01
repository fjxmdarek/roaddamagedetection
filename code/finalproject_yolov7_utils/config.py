"""
Configuration constants and path helpers for the RDD2022 / YOLOv7-tiny project.

E6792 Spring 2026
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CFG_DIR = PROJECT_ROOT / "cfg"
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
FIGURES_DIR = PROJECT_ROOT / "figures"
YOLOV7_DIR = PROJECT_ROOT / "yolov7"

# ── RDD2022 class definitions ─────────────────────────────────────────────
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

CLASS_DESCRIPTIONS = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}

# ── Default training hyper-parameters ─────────────────────────────────────
DEFAULT_IMG_SIZE = 640
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 100
DEFAULT_CONF_THRESH = 0.25
DEFAULT_IOU_THRESH = 0.45

# ── Supported image file extensions ───────────────────────────────────────
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def get_class_names(class_file: str | Path | None = None) -> dict[int, str]:
    """Read a class-names text file and return {index: name} dict.

    If *class_file* is ``None``, use the bundled ``rdd2022_classes.txt``.
    """
    if class_file is None:
        class_file = PROJECT_ROOT / "rdd2022_classes.txt"
    names: dict[int, str] = {}
    with open(class_file, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if line:
                names[idx] = line
    return names
