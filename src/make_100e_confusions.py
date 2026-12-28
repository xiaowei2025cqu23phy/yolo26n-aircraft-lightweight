#!/usr/bin/env python3
"""Run the six final 100-epoch models on MARS20 val to obtain native
Ultralytics confusion matrices (conf=0.25, matching IoU=0.5 by validator)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/mars20_confusion_100e"
DEVICE = os.environ.get("DEVICE", "npu:0")
MODELS = {
    "base_m100": "runs/mars20/base_m100/weights/best.pt",
    "ghost_m100": "runs/mars20/ghost_m100/weights/best.pt",
    "mbv3_m100": "runs/mars20/mbv3_m100/weights/best.pt",
    "mbv3_cbam_m100": "runs/mars20/mbv3_cbam_m100/weights/best.pt",
    "ghost_partial_m100": "runs/mars20/ghost_partial_m100/weights/best.pt",
    "mbv3_partial_m100": "runs/mars20/mbv3_partial_m100/weights/best.pt",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "settings": {
            "data": "MARS20 val150 / 930 boxes, 20 classes",
            "imgsz": 640,
            "conf_threshold": 0.25,
            "match_iou": 0.5,
            "iou_nms": 0.6,
            "max_det": 300,
            "device": DEVICE,
        },
        "models": {},
    }
    for name, weights in MODELS.items():
        print("===", name, time.strftime("%H:%M:%S"), flush=True)
        m = YOLO(str(ROOT / weights))
        r = m.val(
            data=str(ROOT / "data/mars20_lite/mars20_lite.yaml"),
            imgsz=640,
            batch=8,
            device=DEVICE,
            workers=0,
            conf=0.25,
            iou=0.6,
            plots=True,
            project=str(OUT),
            name=name,
            max_det=300,
            save_json=False,
            verbose=False,
        )
        cm = r.confusion_matrix
        mat = np.asarray(cm.matrix).astype(int).tolist()
        out["models"][name] = {
            "matrix": mat,
            "names": {str(k): v for k, v in cm.names.items()},
            "metrics_at_conf_025": {
                "mAP50": float(r.box.map50),
                "mAP50_95": float(r.box.map),
                "precision": float(r.box.mp),
                "recall": float(r.box.mr),
            },
        }
        (OUT / "confusions_100e.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            name, "shape", np.asarray(mat).shape, "diag", np.trace(np.asarray(mat)), "saved", flush=True
        )
    print("DONE", OUT)


if __name__ == "__main__":
    main()
