# Auto-converted from picture.ipynb

# %%
import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from PIL import Image
from IPython.display import display

# %%
# ENGINE_PATH = "/root/road_demo/best_yolo7.engine"
ENGINE_PATH = "/root/road_demo/best_yolo11s.engine"
# ENGINE_PATH = "/root/road_demo/best_yolo11m.engine"

TEST_DIR = "/root/road_demo/test"
SAVE_DIR = "/root/road_demo/result"

IMG_SIZE = 640
CONF_THRES = 0.10
IOU_THRES = 0.45

CLASS_NAMES = ["D00", "D10", "D20", "D40"]

os.makedirs(SAVE_DIR, exist_ok=True)

# %%
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

with open(ENGINE_PATH, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

print("Engine loaded")

# %%
input_shape = (1, 3, IMG_SIZE, IMG_SIZE)
output_shape = (1, 25200, 9)

input_host = cuda.pagelocked_empty(int(np.prod(input_shape)), dtype=np.float32)
output_host = cuda.pagelocked_empty(int(np.prod(output_shape)), dtype=np.float32)

input_device = cuda.mem_alloc(input_host.nbytes)
output_device = cuda.mem_alloc(output_host.nbytes)

bindings = [int(input_device), int(output_device)]
stream = cuda.Stream()

# %%
def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)


def xywh_to_xyxy(x):
    x, y, w, h = x
    return [x - w/2, y - h/2, x + w/2, y + h/2]


def postprocess(output, w, h):
    preds = output.reshape(-1, 9)

    boxes, scores, cls_ids = [], [], []

    for p in preds:
        obj = p[4]
        cls_scores = p[5:]
        cls_id = np.argmax(cls_scores)
        score = obj * cls_scores[cls_id]

        if score < CONF_THRES:
            continue

        x1,y1,x2,y2 = xywh_to_xyxy(p[:4])

        x1 = int(x1/IMG_SIZE*w)
        y1 = int(y1/IMG_SIZE*h)
        x2 = int(x2/IMG_SIZE*w)
        y2 = int(y2/IMG_SIZE*h)

        boxes.append([x1,y1,x2-x1,y2-y1])
        scores.append(float(score))
        cls_ids.append(cls_id)

    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES)

    results = []
    if len(idxs)>0:
        for i in idxs.flatten():
            results.append((boxes[i], scores[i], cls_ids[i]))

    return results

# %%
image_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")])

for img_name in image_files:
    path = os.path.join(TEST_DIR, img_name)
    frame = cv2.imread(path)

    if frame is None:
        print("skip", img_name)
        continue

    h, w = frame.shape[:2]

    inp = preprocess(frame)
    np.copyto(input_host, inp.ravel())

    cuda.memcpy_htod_async(input_device, input_host, stream)
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(output_host, output_device, stream)
    stream.synchronize()

    dets = postprocess(output_host, w, h)

    for box, score, cid in dets:
        x,y,ww,hh = box
        label = f"{CLASS_NAMES[cid]} {score:.2f}"

        cv2.rectangle(frame,(x,y),(x+ww,y+hh),(0,255,0),2)
        cv2.putText(frame,label,(x,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

    save_path = os.path.join(SAVE_DIR, img_name)
    cv2.imwrite(save_path, frame)

    display(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    print(f"{img_name} -> {len(dets)} detections")

# %%


