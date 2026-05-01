"""
Inference utilities for the YOLOv7-tiny road damage detector.

E6792 Spring 2026
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .config import DEFAULT_CONF_THRESH, DEFAULT_IOU_THRESH, CLASS_NAMES
from .utils import draw_bboxes, load_image_rgb


# ── Single-image inference ────────────────────────────────────────────────
def image_inference(
    image_path: str | Path,
    model: Any,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    iou_thresh: float = DEFAULT_IOU_THRESH,
    img_size: int = 640,
    class_names: list[str] | None = None,
    device: str = "cuda:0",
) -> tuple[np.ndarray, list]:
    """Run inference on a single image and return the annotated image + raw detections.

    Parameters
    ----------
    image_path : path to the input image.
    model : a loaded YOLOv7 model (``torch.nn.Module``).
    conf_thresh : confidence threshold.
    iou_thresh : NMS IoU threshold.
    img_size : model input size.
    class_names : list of class name strings.
    device : torch device string.

    Returns
    -------
    annotated : RGB numpy array with drawn bounding boxes.
    detections : list of detection tensors.
    """
    from .utils import show_image

    if class_names is None:
        class_names = CLASS_NAMES

    img_rgb = load_image_rgb(image_path)
    img_resized = cv2.resize(img_rgb, (img_size, img_size))

    # HWC -> CHW, normalise to [0, 1], add batch dim
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        pred = model(img_tensor)[0]

    # NMS (uses torchvision if available through YOLOv7's own utilities)
    try:
        from utils.general import non_max_suppression
    except ImportError:
        from yolov7_utils._nms_fallback import non_max_suppression

    detections = non_max_suppression(pred, conf_thresh, iou_thresh)

    # Draw boxes on the original-resolution image
    boxes_for_draw = []
    if detections[0] is not None and len(detections[0]):
        det = detections[0].cpu().numpy()
        h, w = img_rgb.shape[:2]
        for *xyxy, conf, cls_id in det:
            x1, y1, x2, y2 = xyxy
            cx = ((x1 + x2) / 2) / img_size
            cy = ((y1 + y2) / 2) / img_size
            bw = (x2 - x1) / img_size
            bh = (y2 - y1) / img_size
            boxes_for_draw.append([int(cls_id), cx, cy, bw, bh, conf])

    annotated = draw_bboxes(img_rgb, boxes_for_draw, class_names)
    return annotated, detections


# ── Throughput measurement ────────────────────────────────────────────────
def measure_throughput(
    model: Any,
    img_size: int = 640,
    batch_size: int = 1,
    warmup: int = 50,
    iterations: int = 200,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Measure model throughput in FPS with random input.

    Returns a dict with ``fps``, ``avg_ms``, ``total_s``.
    """
    dummy = torch.randn(batch_size, 3, img_size, img_size).to(device)
    model.eval()

    # warm-up
    for _ in range(warmup):
        with torch.no_grad():
            model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iterations):
        with torch.no_grad():
            model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    total_images = iterations * batch_size
    fps = total_images / elapsed
    avg_ms = (elapsed / total_images) * 1000

    print(f"Throughput: {fps:.1f} FPS | {avg_ms:.2f} ms/image | {elapsed:.2f}s total")
    return {"fps": fps, "avg_ms": avg_ms, "total_s": elapsed}
