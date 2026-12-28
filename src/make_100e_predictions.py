#!/usr/bin/env python3
"""Collect per-image predictions of the six final 100-epoch models on MARS20 val.
Saves class, confidence and xyxy boxes for local example selection / drawing."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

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
        "settings": {"conf": 0.25, "iou_nms": 0.6, "imgsz": 640, "max_det": 300, "device": DEVICE},
        "classes": None,
        "images": {},
    }
    for name, weights in MODELS.items():
        print("===", name, time.strftime("%H:%M:%S"), flush=True)
        m = YOLO(str(ROOT / weights))
        out["classes"] = {str(k): v for k, v in m.names.items()}
        rs = m.predict(
            source=str(ROOT / "data/mars20_lite/images/val"),
            imgsz=640,
            conf=0.25,
            iou=0.6,
            max_det=300,
            device=DEVICE,
            save=False,
            stream=True,
            verbose=False,
        )
        count = 0
        for r in rs:
            stem = Path(r.path).stem
            rec = out["images"].setdefault(stem, {"shape": list(r.orig_shape), "models": {}})
            if r.boxes is None or len(r.boxes) == 0:
                boxes = []
            else:
                xyxy = r.boxes.xyxy.cpu().numpy().round(2).tolist()
                confs = r.boxes.conf.cpu().numpy().round(4).tolist()
                clss = r.boxes.cls.cpu().numpy().astype(int).tolist()
                boxes = [
                    {"cls": c, "conf": f, "xyxy": b} for c, f, b in zip(clss, confs, xyxy, strict=False)
                ]
            rec["models"][name] = boxes
            count += 1
        (OUT / "predictions_100e.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(name, "images", count, "saved", flush=True)
    print("DONE", OUT)


if __name__ == "__main__":
    main()
