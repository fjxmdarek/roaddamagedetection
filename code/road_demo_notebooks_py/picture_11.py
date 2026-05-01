# Auto-converted from picture_11.ipynb

# %%
import os, cv2, io
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from PIL import Image
from IPython.display import display

IMG_SIZE = 640
CONF_THRES = 0.10
IOU_THRES = 0.45

CLASS_NAMES = ["D00", "D10", "D20", "D40"]

ENGINE_PATH = "/root/road_demo/best_yolo11s.engine"
# ENGINE_PATH = "/root/road_demo/best_yolo11m.engine"

TEST_DIR = "/root/road_demo/test"
SAVE_DIR = "/root/road_demo/result_yolo11"

os.makedirs(SAVE_DIR, exist_ok=True)

# %%
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

with open(ENGINE_PATH, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

print("Engine loaded:", ENGINE_PATH)
for i in range(engine.num_bindings):
    print(i, engine.get_binding_name(i), engine.get_binding_shape(i), engine.get_binding_dtype(i))

# %%
input_shape = tuple(engine.get_binding_shape(0))
output_shape = tuple(engine.get_binding_shape(1))

print("input_shape:", input_shape)
print("output_shape:", output_shape)

input_host = cuda.pagelocked_empty(int(np.prod(input_shape)), dtype=np.float32)
output_host = cuda.pagelocked_empty(int(np.prod(output_shape)), dtype=np.float32)

input_device = cuda.mem_alloc(input_host.nbytes)
output_device = cuda.mem_alloc(output_host.nbytes)

bindings = [int(input_device), int(output_device)]
stream = cuda.Stream()

print("Buffers allocated.")

# %%
def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


def postprocess_yolo11(output, orig_w, orig_h):
    out = output.reshape(output_shape)

    # Common YOLO11 ONNX output: [1, 8, 8400]
    if len(out.shape) == 3 and out.shape[1] == 8:
        preds = out[0].T  # [8400, 8]
    elif len(out.shape) == 3 and out.shape[2] == 8:
        preds = out[0]    # [8400, 8]
    else:
        raise ValueError(f"Unexpected YOLO11 output shape: {out.shape}")

    boxes = []
    scores = []
    cls_ids = []

    for p in preds:
        x, y, w, h = p[:4]
        cls_scores = p[4:]

        cls_id = int(np.argmax(cls_scores))
        score = float(cls_scores[cls_id])

        if score < CONF_THRES:
            continue

        x1 = int((x - w / 2) / IMG_SIZE * orig_w)
        y1 = int((y - h / 2) / IMG_SIZE * orig_h)
        x2 = int((x + w / 2) / IMG_SIZE * orig_w)
        y2 = int((y + h / 2) / IMG_SIZE * orig_h)

        x1 = max(0, min(x1, orig_w - 1))
        y1 = max(0, min(y1, orig_h - 1))
        x2 = max(0, min(x2, orig_w - 1))
        y2 = max(0, min(y2, orig_h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        cls_ids.append(cls_id)

    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES)

    results = []
    if len(idxs) > 0:
        for i in idxs.flatten():
            results.append((boxes[i], scores[i], cls_ids[i]))

    return results

# %%
image_files = sorted([
    f for f in os.listdir(TEST_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

for img_name in image_files:
    path = os.path.join(TEST_DIR, img_name)
    frame = cv2.imread(path)

    if frame is None:
        print("skip", img_name)
        continue

    orig_h, orig_w = frame.shape[:2]

    inp = preprocess(frame)
    np.copyto(input_host, inp.ravel())

    cuda.memcpy_htod_async(input_device, input_host, stream)
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(output_host, output_device, stream)
    stream.synchronize()

    dets = postprocess_yolo11(output_host, orig_w, orig_h)

    for box, score, cid in dets:
        x, y, w, h = box
        label = f"{CLASS_NAMES[cid]} {score:.2f}"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame, label, (x, max(y - 5, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (0, 255, 0), 2, cv2.LINE_AA
        )

    save_path = os.path.join(SAVE_DIR, img_name)
    cv2.imwrite(save_path, frame)

    print(f"{img_name}: {len(dets)} detections")
    display(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

# %%


# %%


