#!/usr/bin/env python3
"""Fine-grained transfer run for YOLO26n variants on MARS20 (20 aircraft types).

Use file-system tensor sharing for hosts with limited shared memory.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_OFFLINE", "1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/mars20_lite/mars20_lite.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--task", default="detect")
    args = ap.parse_args()

    import torch.multiprocessing as mp

    if "file_system" in mp.get_all_sharing_strategies():
        mp.set_sharing_strategy("file_system")
    from ultralytics import YOLO

    project = ROOT / "runs" / "mars20"
    t0 = time.perf_counter()
    print(
        f"[info] MS20 fine-tune model={args.model} name={args.name} epochs={args.epochs} "
        f"imgsz={args.imgsz} batch={args.batch} workers={args.workers} fraction={args.fraction}",
        flush=True,
    )
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        fraction=args.fraction,
        seed=args.seed,
        project=str(project),
        name=args.name,
        exist_ok=True,
        val=True,
        plots=False,
        save=True,
        save_period=-1,
        verbose=True,
        amp=args.amp,
        cache=args.cache,
        task=args.task,
        max_det=300,
    )
    elapsed = time.perf_counter() - t0
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    v = YOLO(str(best)).val(
        data=args.data,
        imgsz=args.imgsz,
        batch=min(args.batch, 8),
        device=args.device,
        verbose=False,
        plots=False,
        workers=0,
        max_det=300,
    )
    b = v.box
    metrics = {
        "precision": round(float(b.mp), 4),
        "recall": round(float(b.mr), 4),
        "mAP50": round(float(b.map50), 4),
        "mAP50_95": round(float(b.map), 4),
        "per_class_mAP50": {
            v.names[int(i)]: round(float(x), 4)
            for i, x in zip(getattr(b, "ap_class_index", []), b.ap50, strict=False)
        },
    }
    summary = {
        "run": args.name,
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "fraction": args.fraction,
        "seed": args.seed,
        "amp": args.amp,
        "elapsed_s": round(elapsed, 1),
        "best": best.relative_to(ROOT).as_posix(),
        "save_dir": save_dir.relative_to(ROOT).as_posix(),
        "metrics": metrics,
    }
    out = ROOT / "runs" / f"mars20_{args.name}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False)[:3000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
