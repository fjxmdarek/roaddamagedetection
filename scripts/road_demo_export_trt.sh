#!/usr/bin/env bash
set -e

# Purpose: minimal road_demo export flow: best.pt -> best.onnx -> best.engine
# Usage:
#   bash scripts/road_demo_export_trt.sh /root/road_demo/11m /root/road_demo/best_yolo11m.engine

MODEL_DIR="${1:-/root/road_demo/11m}"
ENGINE_OUT="${2:-/root/road_demo/best_yolo11m.engine}"
PT_PATH="${MODEL_DIR}/best.pt"
ONNX_PATH="${MODEL_DIR}/best.onnx"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

if [ ! -f "${PT_PATH}" ]; then
  echo "ERROR: not found: ${PT_PATH}"
  exit 1
fi

if ! command -v yolo >/dev/null 2>&1; then
  echo "ERROR: yolo command not found. Please install ultralytics first."
  exit 1
fi

if [ ! -x "${TRTEXEC}" ] && ! command -v trtexec >/dev/null 2>&1; then
  echo "ERROR: trtexec not found."
  exit 1
fi

echo "[1/2] Exporting ONNX from ${PT_PATH} ..."
yolo mode=export \
  model="${PT_PATH}" \
  format=onnx \
  imgsz=640 \
  opset=12 \
  simplify=True \
  nms=False \
  dynamic=False

if [ ! -f "${ONNX_PATH}" ]; then
  echo "ERROR: ONNX not found after export: ${ONNX_PATH}"
  exit 1
fi

TRTEXEC_CMD="trtexec"
if [ -x "${TRTEXEC}" ]; then
  TRTEXEC_CMD="${TRTEXEC}"
fi

echo "[2/2] Building TensorRT engine ..."
"${TRTEXEC_CMD}" \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_OUT}" \
  --fp16 \
  --workspace=512

echo "Done. Engine saved to: ${ENGINE_OUT}"
