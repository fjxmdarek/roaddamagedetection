"""
TensorRT inference on Jetson Nano for YOLOv7-tiny road damage detection.

Loads a serialised TensorRT engine, runs inference on images or video,
draws detections, saves results, and reports latency / FPS.

Style follows assign5 trt_inference.py.

E6792 Spring 2026
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# TensorRT + PyCUDA — available on Jetson with JetPack
import tensorrt as trt
import pycuda.autoinit  # noqa: F401  (initialises CUDA context)
import pycuda.driver as cuda


# ── Constants ────────────────────────────────────────────────────────────────
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES = ["D00", "D10", "D20", "D40"]

PALETTE = [
    (0, 255, 0),    # D00 — green
    (255, 0, 0),    # D10 — red
    (0, 165, 255),  # D20 — orange
    (0, 0, 255),    # D40 — blue
]


# ── Argument parsing ─────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TensorRT inference on Jetson Nano.")
    p.add_argument("--engine", required=True, help="Path to .engine file.")
    p.add_argument("--input", required=True, help="Path to image, directory of images, or video file.")
    p.add_argument("--output", default="results", help="Output directory for annotated images / video.")
    p.add_argument("--img-size", type=int, default=640, help="Model input size.")
    p.add_argument("--conf-thresh", type=float, default=0.25, help="Confidence threshold.")
    p.add_argument("--iou-thresh", type=float, default=0.45, help="NMS IoU threshold.")
    p.add_argument("--classes", default=None, help="Path to class names text file.")
    return p.parse_args()


# ── Host / device memory helper ──────────────────────────────────────────────
class HostDeviceMem:
    def __init__(self, host_mem, device_mem, shape, dtype):
        self.host = host_mem
        self.device = device_mem
        self.shape = shape
        self.dtype = dtype


# ── TensorRT engine wrapper ──────────────────────────────────────────────────
class TrtInfer:
    """Minimal TensorRT engine wrapper for single-batch inference."""

    def __init__(self, engine_path: str):
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs: list[HostDeviceMem] = []
        self.outputs: list[HostDeviceMem] = []
        self.bindings: list[int] = []

        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            shape = tuple(self.engine.get_binding_shape(i))
            size = int(np.prod(shape))

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            mem = HostDeviceMem(host_mem, device_mem, shape, dtype)
            if self.engine.binding_is_input(i):
                self.inputs.append(mem)
            else:
                self.outputs.append(mem)

    def infer(self, input_data: np.ndarray) -> list[np.ndarray]:
        np.copyto(self.inputs[0].host, input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0].device, self.inputs[0].host, self.stream)

        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)

        results = []
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out.host, out.device, self.stream)
        self.stream.synchronize()

        for out in self.outputs:
            results.append(out.host.reshape(out.shape).copy())
        return results


# ── Pre/post processing ──────────────────────────────────────────────────────
def preprocess(img_bgr: np.ndarray, img_size: int) -> np.ndarray:
    """Resize, BGR→RGB, HWC→CHW, normalise to [0,1], add batch dim."""
    img = cv2.resize(img_bgr, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)  # CHW
    img = np.expand_dims(img, 0)  # NCHW
    return np.ascontiguousarray(img)


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=np.int64)


def postprocess(
    outputs: list[np.ndarray],
    conf_thresh: float,
    iou_thresh: float,
    img_size: int,
    orig_h: int,
    orig_w: int,
    num_classes: int = 4,
) -> list[tuple[np.ndarray, float, int]]:
    """Parse raw TensorRT output into a list of (xyxy, conf, class_id) detections."""
    # YOLOv7 exported with --grid produces shape [1, num_dets, 5+nc]
    pred = outputs[0]
    if pred.ndim == 3:
        pred = pred[0]  # remove batch dim → [num_dets, 5+nc]

    # columns: cx, cy, w, h, obj_conf, cls0, cls1, ...
    obj_conf = pred[:, 4]
    mask = obj_conf > conf_thresh
    pred = pred[mask]

    if len(pred) == 0:
        return []

    # class scores = obj_conf * class_prob
    class_probs = pred[:, 5 : 5 + num_classes]
    class_ids = class_probs.argmax(axis=1)
    class_scores = class_probs[np.arange(len(pred)), class_ids]
    scores = pred[:, 4] * class_scores

    score_mask = scores > conf_thresh
    pred = pred[score_mask]
    scores = scores[score_mask]
    class_ids = class_ids[score_mask]

    if len(pred) == 0:
        return []

    boxes = xywh2xyxy(pred[:, :4])

    # per-class NMS
    detections = []
    for cls in range(num_classes):
        cls_mask = class_ids == cls
        if not cls_mask.any():
            continue
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        keep = nms(cls_boxes, cls_scores, iou_thresh)
        for k in keep:
            detections.append((cls_boxes[k], cls_scores[k], cls))

    # scale boxes back to original image size
    scale_x = orig_w / img_size
    scale_y = orig_h / img_size
    result = []
    for box, score, cls_id in detections:
        box_scaled = box.copy()
        box_scaled[0] *= scale_x
        box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y
        box_scaled[3] *= scale_y
        result.append((box_scaled.astype(int), float(score), int(cls_id)))

    return result


# ── Drawing ──────────────────────────────────────────────────────────────────
def draw_detections(
    img: np.ndarray,
    detections: list[tuple[np.ndarray, float, int]],
    class_names: list[str],
) -> np.ndarray:
    for box, score, cls_id in detections:
        x1, y1, x2, y2 = box
        colour = PALETTE[cls_id % len(PALETTE)]
        thickness = max(1, int(0.002 * max(img.shape[:2])))
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
        label = f"{class_names[cls_id]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), colour, -1)
        cv2.putText(img, label, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # Load class names
    class_names = CLASS_NAMES
    if args.classes and os.path.isfile(args.classes):
        with open(args.classes, "r") as f:
            class_names = [l.strip() for l in f if l.strip()]

    num_classes = len(class_names)

    # Load TRT engine
    print(f"Loading TensorRT engine: {args.engine}")
    trt_model = TrtInfer(args.engine)

    os.makedirs(args.output, exist_ok=True)

    input_path = Path(args.input)
    inference_times: list[float] = []
    e2e_times: list[float] = []

    # ── Image directory or single image ──────────────────────────────────
    image_paths = []
    if input_path.is_dir():
        image_paths = sorted(
            p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
    elif input_path.suffix.lower() in IMAGE_SUFFIXES:
        image_paths = [input_path]

    if image_paths:
        print(f"Running inference on {len(image_paths)} image(s)...")
        for img_path in image_paths:
            t0 = time.perf_counter()

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                print(f"  WARNING: cannot read {img_path}, skipping.")
                continue
            orig_h, orig_w = img_bgr.shape[:2]

            blob = preprocess(img_bgr, args.img_size)

            t_inf_start = time.perf_counter()
            outputs = trt_model.infer(blob)
            t_inf_end = time.perf_counter()
            inference_times.append(t_inf_end - t_inf_start)

            dets = postprocess(outputs, args.conf_thresh, args.iou_thresh,
                               args.img_size, orig_h, orig_w, num_classes)
            annotated = draw_detections(img_bgr, dets, class_names)

            out_path = os.path.join(args.output, img_path.name)
            cv2.imwrite(out_path, annotated)

            t1 = time.perf_counter()
            e2e_times.append(t1 - t0)

            print(f"  {img_path.name}: {len(dets)} detections, "
                  f"inf={inference_times[-1]*1000:.1f}ms, e2e={e2e_times[-1]*1000:.1f}ms")

    # ── Video ────────────────────────────────────────────────────────────
    elif input_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        print(f"Running inference on video: {input_path}")
        cap = cv2.VideoCapture(str(input_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_src = cap.get(cv2.CAP_PROP_FPS)

        out_video = os.path.join(args.output, f"detected_{input_path.name}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_video, fourcc, fps_src, (w, h))

        frame_idx = 0
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            blob = preprocess(frame, args.img_size)

            t_inf_start = time.perf_counter()
            outputs = trt_model.infer(blob)
            t_inf_end = time.perf_counter()
            inference_times.append(t_inf_end - t_inf_start)

            dets = postprocess(outputs, args.conf_thresh, args.iou_thresh,
                               args.img_size, h, w, num_classes)
            annotated = draw_detections(frame, dets, class_names)
            writer.write(annotated)

            t1 = time.perf_counter()
            e2e_times.append(t1 - t0)
            frame_idx += 1

        cap.release()
        writer.release()
        print(f"Output video saved to: {out_video}")

    else:
        print(f"ERROR: unsupported input: {input_path}")
        sys.exit(1)

    # ── Summary ──────────────────────────────────────────────────────────
    if inference_times:
        avg_inf = np.mean(inference_times) * 1000
        avg_e2e = np.mean(e2e_times) * 1000
        fps_inf = 1000.0 / avg_inf if avg_inf > 0 else 0
        fps_e2e = 1000.0 / avg_e2e if avg_e2e > 0 else 0
        print("")
        print("========== Performance Summary ==========")
        print(f"  Frames / images processed : {len(inference_times)}")
        print(f"  Avg inference time        : {avg_inf:.2f} ms  ({fps_inf:.1f} FPS)")
        print(f"  Avg end-to-end time       : {avg_e2e:.2f} ms  ({fps_e2e:.1f} FPS)")
        print("==========================================")


if __name__ == "__main__":
    main()
