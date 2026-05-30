#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OMP_NUM_THREADS=1 PYTHONPATH="$ROOT_DIR" python demo/src/train_mac_demo.py \
  --config demo/config/config_medical_demo.yaml
