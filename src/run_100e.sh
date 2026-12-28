#!/usr/bin/env bash
# Run from any working directory after data preparation and weight construction.
set -euo pipefail
cd "$(dirname "$0")/.."
device="${DEVICE:-npu:0}"
common=(--data data/mars20_lite/mars20_lite.yaml --epochs 100 --imgsz 640
        --batch 32 --workers 0 --fraction 0.25 --seed 0 --device "$device")

train() {
  local name="$1" trainer="$2"
  shift 2
  echo "=== START $name $(date '+%F %T') ==="
  python -u "src/$trainer.py" --name "$name" "$@" "${common[@]}" \
    2>&1 | tee "runs/logs/$name.log"
  echo "=== END $name $(date '+%F %T') ==="
}

mkdir -p runs/logs
train base_m100          finetune_mars20  --model weights/yolo26n.pt
train ghost_m100         finetune_mars20  --model weights/yolo26n-ghost.pt
train mbv3_m100          finetune_mbv3    --arch mbv3
train mbv3_cbam_m100     finetune_mbv3    --arch mbv3_cbam
train ghost_partial_m100 finetune_partial --arch ghost_partial
train mbv3_partial_m100  finetune_partial --arch mbv3_partial
