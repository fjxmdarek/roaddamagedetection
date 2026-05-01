"""
General utility functions for the RDD2022 / YOLOv7-tiny project.
Includes visualisation helpers, bounding-box format converters, and file I/O.

E6792 Spring 2026
"""

from __future__ import annotations

import colorsys
import random
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_NAMES, NUM_CLASSES


# ── Colour palette (deterministic) ────────────────────────────────────────
def _build_palette(n: int, seed: int = 0) -> list[tuple[int, int, int]]:
    hsv = [(x / n, 1.0, 1.0) for x in range(n)]
    rgb = [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*h)) for h in hsv]
    rng = random.Random(seed)
    rng.shuffle(rgb)
    return rgb


PALETTE = _build_palette(NUM_CLASSES)


# ── Bounding-box drawing ──────────────────────────────────────────────────
def draw_bboxes(
    image: np.ndarray,
    boxes: Sequence[Sequence[float]],
    class_names: list[str] | None = None,
    conf_thresh: float = 0.0,
) -> np.ndarray:
    """Draw YOLO-format detections onto an image (in-place).

    Each entry in *boxes* should be ``[class_id, cx, cy, w, h]`` (normalised)
    or ``[class_id, cx, cy, w, h, conf]``.
    """
    if class_names is None:
        class_names = CLASS_NAMES
    img = image.copy()
    h, w = img.shape[:2]

    for box in boxes:
        cls_id = int(box[0])
        cx, cy, bw, bh = box[1], box[2], box[3], box[4]
        conf = box[5] if len(box) > 5 else 1.0
        if conf < conf_thresh:
            continue

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        colour = PALETTE[cls_id % len(PALETTE)]
        thickness = max(1, int(0.002 * max(h, w)))
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)

        label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        if conf < 1.0:
            label = f"{label} {conf:.2f}"
        (tw, th_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th_text - 4), (x1 + tw, y1), colour, -1)
        cv2.putText(img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


# ── Visualisation helpers ─────────────────────────────────────────────────
def show_image(image: np.ndarray, title: str = "", figsize: tuple[int, int] = (10, 8)) -> None:
    """Display an RGB image with matplotlib."""
    plt.figure(figsize=figsize)
    plt.imshow(image)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image file and return it as an RGB numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 150) -> None:
    """Save a matplotlib figure to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
