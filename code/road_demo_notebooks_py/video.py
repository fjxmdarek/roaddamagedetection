# Auto-converted from video.ipynb

# %%
import cv2
import time
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import io
from PIL import Image
import IPython
from IPython.display import display

ENGINE_PATH = "/root/road_demo/best_yolo7.engine"
# ENGINE_PATH = "/root/road_demo/best_yolo11s.engine"
# ENGINE_PATH = "/root/road_demo/best_yolo11m.engine"

IMG_SIZE = 640
CONF_THRES = 0.2
IOU_THRES = 0.45

CLASS_NAMES = ["D00", "D10", "D20", "D40"]

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# %%
def show_array(a, fmt="jpeg"):
    f = io.BytesIO()
    Image.fromarray(a).save(f, fmt)
    display(IPython.display.Image(data=f.getvalue()))

# %%
def load_engine(engine_path):
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

engine = load_engine(ENGINE_PATH)
context = engine.create_execution_context()

print("TensorRT engine loaded.")
print("Number of bindings:", engine.num_bindings)

for i in range(engine.num_bindings):
    print(i, engine.get_binding_name(i), engine.get_binding_shape(i), engine.get_binding_dtype(i))

# %%
def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


def xywh_to_xyxy(xywh):
    x, y, w, h = xywh
    return [
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2,
    ]


def postprocess(output, orig_w, orig_h):
    preds = output.reshape(-1, 9)  # YOLOv7 output: [25200, 9]

    boxes = []
    scores = []
    class_ids = []

    for pred in preds:
        obj_conf = pred[4]
        class_scores = pred[5:]

        cls_id = int(np.argmax(class_scores))
        cls_conf = class_scores[cls_id]
        score = obj_conf * cls_conf

        if score < CONF_THRES:
            continue

        x1, y1, x2, y2 = xywh_to_xyxy(pred[:4])

        x1 = int(x1 / IMG_SIZE * orig_w)
        y1 = int(y1 / IMG_SIZE * orig_h)
        x2 = int(x2 / IMG_SIZE * orig_w)
        y2 = int(y2 / IMG_SIZE * orig_h)

        x1 = max(0, min(x1, orig_w - 1))
        y1 = max(0, min(y1, orig_h - 1))
        x2 = max(0, min(x2, orig_w - 1))
        y2 = max(0, min(y2, orig_h - 1))

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(float(score))
        class_ids.append(cls_id)

    indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES)

    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            results.append((boxes[i], scores[i], class_ids[i]))

    return results

# %%
input_shape = (1, 3, IMG_SIZE, IMG_SIZE)
output_shape = (1, 25200, 9)

input_host = cuda.pagelocked_empty(int(np.prod(input_shape)), dtype=np.float32)
output_host = cuda.pagelocked_empty(int(np.prod(output_shape)), dtype=np.float32)

input_device = cuda.mem_alloc(input_host.nbytes)
output_device = cuda.mem_alloc(output_host.nbytes)

bindings = [int(input_device), int(output_device)]
stream = cuda.Stream()

print("Buffers allocated.")

# %%
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open /dev/video0")

print("Video feed started. Press Interrupt Kernel to stop.")

try:
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break

        orig_h, orig_w = frame.shape[:2]

        inp = preprocess(frame)
        np.copyto(input_host, inp.ravel())

        cuda.memcpy_htod_async(input_device, input_host, stream)
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(output_host, output_device, stream)
        stream.synchronize()

        detections = postprocess(output_host, orig_w, orig_h)

        for box, score, cls_id in detections:
            x, y, w, h = box
            label = f"{CLASS_NAMES[cls_id]} {score:.2f}"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        cv2.putText(
            frame,
            f"YOLOv7 TRT | FPS: {fps:.1f} | Det: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        show_array(frame_rgb)

        IPython.display.clear_output(wait=True)

except KeyboardInterrupt:
    print("Video stopped.")

finally:
    cap.release()
    print("Camera released.")

# %%


