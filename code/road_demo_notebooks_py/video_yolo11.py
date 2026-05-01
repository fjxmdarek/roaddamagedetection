# Auto-converted from video_yolo11.ipynb

# %%
import cv2
import time
import io
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

from PIL import Image as PILImage
from IPython.display import Image as IPyImage, display, clear_output

# %%
# =========================
# Config
# =========================

ENGINE_PATH = "engines/best_yolo11s.engine"
# ENGINE_PATH = "engines/best_yolo11m.engine"

IMG_SIZE = 640
CONF_THRES = 0.30
IOU_THRES = 0.45
DISPLAY_EVERY = 3

TOPK_BEFORE_NMS = 1000

CLASS_NAMES = [
    "longitudinal crack",
    "transverse crack",
    "alligator crack",
    "pothole"
]

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# %%
# =========================
# Display helper
# =========================

def show_array(a, fmt="jpeg"):
    f = io.BytesIO()
    PILImage.fromarray(a).save(f, fmt)
    display(IPyImage(data=f.getvalue()))

# %%
# =========================
# Load TensorRT engine
# =========================

with open(ENGINE_PATH, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

print("Engine loaded:", ENGINE_PATH)
print("Number of bindings:", engine.num_bindings)

for i in range(engine.num_bindings):
    print(
        i,
        engine.get_binding_name(i),
        engine.get_binding_shape(i),
        engine.get_binding_dtype(i),
    )

input_shape = tuple(engine.get_binding_shape(0))
output_shape = tuple(engine.get_binding_shape(1))

print("Input shape:", input_shape)
print("Output shape:", output_shape)

num_classes = len(CLASS_NAMES)
expected_channel = 4 + num_classes

if len(output_shape) == 3:
    if output_shape[1] == expected_channel:
        print("YOLO11 output layout detected: [1, 4+classes, 8400]")
    elif output_shape[2] == expected_channel:
        print("YOLO11 output layout detected: [1, 8400, 4+classes]")
    else:
        raise ValueError(
            f"Output shape {output_shape} does not match "
            f"4 + num_classes = {expected_channel}"
        )
else:
    raise ValueError(f"Unexpected output shape: {output_shape}")


# %%
# =========================
# Allocate buffers
# =========================

input_host = cuda.pagelocked_empty(int(np.prod(input_shape)), dtype=np.float32)
output_host = cuda.pagelocked_empty(int(np.prod(output_shape)), dtype=np.float32)

input_device = cuda.mem_alloc(input_host.nbytes)
output_device = cuda.mem_alloc(output_host.nbytes)

bindings = [int(input_device), int(output_device)]
stream = cuda.Stream()

print("Buffers allocated.")

# %%
# =========================
# Preprocess
# =========================

def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


# =========================
# YOLO11 postprocess
# =========================

def postprocess_yolo11_fast(output, orig_w, orig_h):
    out = output.reshape(output_shape)

    # Current expected output:
    # [1, 8, 8400] for 4 classes
    # 8 = 4 box values + 4 class scores
    if len(out.shape) == 3 and out.shape[1] == expected_channel:
        preds = out[0].T          # [8400, 8]
    elif len(out.shape) == 3 and out.shape[2] == expected_channel:
        preds = out[0]            # [8400, 8]
    else:
        raise ValueError(
            f"Unexpected YOLO11 output shape: {out.shape}, "
            f"expected channel = {expected_channel}"
        )

    boxes_raw = preds[:, :4]
    cls_scores = preds[:, 4:]

    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(preds)), cls_ids]

    # Confidence filter
    mask = scores >= CONF_THRES
    boxes_raw = boxes_raw[mask]
    scores = scores[mask]
    cls_ids = cls_ids[mask]

    if len(scores) == 0:
        return []

    # Top-K before NMS to reduce NMS cost
    if len(scores) > TOPK_BEFORE_NMS:
        topk_idx = np.argpartition(scores, -TOPK_BEFORE_NMS)[-TOPK_BEFORE_NMS:]
        boxes_raw = boxes_raw[topk_idx]
        scores = scores[topk_idx]
        cls_ids = cls_ids[topk_idx]

    x = boxes_raw[:, 0]
    y = boxes_raw[:, 1]
    w = boxes_raw[:, 2]
    h = boxes_raw[:, 3]

    x1 = ((x - w / 2) / IMG_SIZE * orig_w).astype(np.int32)
    y1 = ((y - h / 2) / IMG_SIZE * orig_h).astype(np.int32)
    x2 = ((x + w / 2) / IMG_SIZE * orig_w).astype(np.int32)
    y2 = ((y + h / 2) / IMG_SIZE * orig_h).astype(np.int32)

    x1 = np.clip(x1, 0, orig_w - 1)
    y1 = np.clip(y1, 0, orig_h - 1)
    x2 = np.clip(x2, 0, orig_w - 1)
    y2 = np.clip(y2, 0, orig_h - 1)

    valid = (x2 > x1) & (y2 > y1)

    x1 = x1[valid]
    y1 = y1[valid]
    x2 = x2[valid]
    y2 = y2[valid]
    scores = scores[valid]
    cls_ids = cls_ids[valid]

    if len(scores) == 0:
        return []

    boxes_np = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

    boxes = boxes_np.tolist()
    scores_list = scores.astype(float).tolist()

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores_list,
        CONF_THRES,
        IOU_THRES
    )

    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            results.append(
                (
                    boxes[i],
                    scores_list[i],
                    int(cls_ids[i])
                )
            )

    return results


# =========================
# Draw detections
# =========================

def draw_detections(frame, detections):
    for box, score, cls_id in detections:
        x, y, w, h = box

        if 0 <= cls_id < len(CLASS_NAMES):
            cls_name = CLASS_NAMES[cls_id]
        else:
            cls_name = f"class_{cls_id}"

        label = f"{cls_name} {score:.2f}"

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            label,
            (x, max(y - 5, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )


# %%
# =========================
# Webcam loop
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open /dev/video0")

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Video started. Interrupt Kernel to stop.")

frame_id = 0
prev_time = time.time()

try:
    while True:
        loop_start = time.time()

        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame.")
            break

        orig_h, orig_w = frame.shape[:2]

        # Preprocess
        t0 = time.time()
        inp = preprocess(frame)
        np.copyto(input_host, inp.ravel())
        t1 = time.time()

        # TensorRT inference
        cuda.memcpy_htod_async(input_device, input_host, stream)

        context.execute_async_v2(
            bindings=bindings,
            stream_handle=stream.handle
        )

        cuda.memcpy_dtoh_async(output_host, output_device, stream)
        stream.synchronize()

        t2 = time.time()

        # Postprocess
        detections = postprocess_yolo11_fast(output_host, orig_w, orig_h)
        t3 = time.time()

        # Draw
        draw_detections(frame, detections)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        pre_ms = (t1 - t0) * 1000
        trt_ms = (t2 - t1) * 1000
        post_ms = (t3 - t2) * 1000

        cv2.putText(
            frame,
            f"YOLO11 TRT | FPS: {fps:.1f} | Det: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"pre {pre_ms:.1f} ms | TRT {trt_ms:.1f} ms | post {post_ms:.1f} ms",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        # Jupyter display
        if frame_id % DISPLAY_EVERY == 0:
            display_start = time.time()

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            clear_output(wait=True)
            show_array(frame_rgb)

            display_ms = (time.time() - display_start) * 1000
            print(
                f"pre: {pre_ms:.2f} ms | "
                f"TRT: {trt_ms:.2f} ms | "
                f"post: {post_ms:.2f} ms | "
                f"display: {display_ms:.2f} ms | "
                f"detections: {len(detections)}"
            )

        frame_id += 1

except KeyboardInterrupt:
    print("Video stopped.")

finally:
    cap.release()
    print("Camera released.")

# %%


