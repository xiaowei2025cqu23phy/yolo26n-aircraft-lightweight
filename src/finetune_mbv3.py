#!/usr/bin/env python3
"""Trainer for MobileNetV3-style YOLO26n variants.

Ultralytics' Model.train() rebuilds the architecture from
model.yaml before training. For the MobileNetV3 variants the yaml is still the
base yolo26n.yaml, so the default detector trainer would rebuild a plain YOLO26n
(and silently discard the MobileNetV3 backbone). Here DetectionTrainer.get_model
applies the custom backbone (and optional CBAM) to the template before loading
pretrained weights, so the saved checkpoints really contain the custom modules.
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
    ap.add_argument("--data", default="data/mars20_lite/mars20_lite.yaml")
    ap.add_argument("--arch", choices=["mbv3", "mbv3_cbam"], required=True)
    ap.add_argument(
        "--weights",
        default=None,
        help="initial weights (80-class public or earlier 20-class checkpoint)",
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--warmup-epochs", type=float, default=None)
    args = ap.parse_args()

    import torch.multiprocessing as mp

    if "file_system" in mp.get_all_sharing_strategies():
        mp.set_sharing_strategy("file_system")
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel

    from add_cbam import LAYERS, add_cbam
    from build_mobilenetv3 import replace_backbone

    class ArchTrainer(DetectionTrainer):
        arch = args.arch

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
            model = self.set_model_names_for_load(model)
            replace_backbone(model)
            if self.arch == "mbv3_cbam":
                add_cbam(model, LAYERS, self.args.imgsz)
            if weights:
                model.load(weights)
            return model

    if args.weights is None:
        args.weights = (
            "weights/yolo26n-mobilenetv3.pt"
            if args.arch == "mbv3"
            else "weights/yolo26n-mobilenetv3-cbam.pt"
        )

    project = ROOT / "runs" / "mars20"
    t0 = time.perf_counter()
    print(
        f"[info] MBV3 arch={args.arch} weights={args.weights} name={args.name} epochs={args.epochs} "
        f"imgsz={args.imgsz} batch={args.batch} fraction={args.fraction}",
        flush=True,
    )
    model = YOLO(args.weights)
    # record the actual module types to catch any architecture fallback
    first = type(model.model.model[0]).__name__
    fourth = type(model.model.model[4]).__name__
    print(f"[info] loaded topology: layer0={first}, layer4={fourth}", flush=True)

    kw = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "fraction": args.fraction,
        "seed": args.seed,
        "project": str(project),
        "name": args.name,
        "exist_ok": True,
        "val": True,
        "plots": False,
        "save": True,
        "save_period": -1,
        "verbose": True,
        "amp": args.amp,
        "cache": False,
        "task": "detect",
        "max_det": 300,
        "trainer": ArchTrainer,
    }
    if args.lr0 is not None:
        kw["lr0"] = args.lr0
    if args.warmup_epochs is not None:
        kw["warmup_epochs"] = args.warmup_epochs
    model.train(**kw)

    elapsed = time.perf_counter() - t0
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    # verify that the saved checkpoint kept the custom topology
    vm = YOLO(str(best))
    topo = [type(vm.model.model[i]).__name__ for i in (0, 4, 16)]
    print("[info] saved-best topology:", topo, flush=True)
    if topo[0] != "Conv2dNormActivation" or "InvertedResidual" not in topo[1]:
        raise RuntimeError(f"architecture was lost in saved checkpoint: {topo}")
    if args.arch == "mbv3_cbam" and topo[2] != "Sequential":
        raise RuntimeError(f"CBAM wrapper missing in saved checkpoint: {topo}")
    v = vm.val(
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
        "topology_saved": topo,
        "params_saved": sum(p.numel() for p in vm.model.parameters()),
    }
    summary = {
        "run": args.name,
        "arch": args.arch,
        "weights": args.weights,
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
