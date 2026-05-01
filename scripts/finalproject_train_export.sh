#!/usr/bin/env bash
set -e

# Purpose: run finalproject setup + train (train.sh includes ONNX export)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FINALPROJECT_DIR="${1:-${WORKSPACE_DIR}/e6792-2026spring-finalproject-alim}"

if [ ! -d "${FINALPROJECT_DIR}" ]; then
  echo "ERROR: finalproject directory not found: ${FINALPROJECT_DIR}"
  exit 1
fi

cd "${FINALPROJECT_DIR}"

if [ ! -f "setup.sh" ] || [ ! -f "train.sh" ]; then
  echo "ERROR: setup.sh or train.sh not found in ${FINALPROJECT_DIR}"
  exit 1
fi

chmod +x setup.sh train.sh

echo "[1/2] Running setup.sh ..."
./setup.sh

echo "[2/2] Running train.sh (includes ONNX export) ..."
./train.sh

echo "Done. Check ONNX at: ${FINALPROJECT_DIR}/weights/rdd2022-yolov7-tiny.onnx"
