#!/usr/bin/env bash
set -e

# Purpose: run finalproject deploy_nano.sh on Jetson Nano

FINALPROJECT_DIR="${1:-$(pwd)}"

if [ ! -d "${FINALPROJECT_DIR}" ]; then
  echo "ERROR: directory not found: ${FINALPROJECT_DIR}"
  exit 1
fi

if [ ! -f "${FINALPROJECT_DIR}/deploy_nano.sh" ]; then
  echo "ERROR: deploy_nano.sh not found in ${FINALPROJECT_DIR}"
  exit 1
fi

cd "${FINALPROJECT_DIR}"
chmod +x deploy_nano.sh
./deploy_nano.sh
