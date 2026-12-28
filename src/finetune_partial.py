#!/usr/bin/env python3
"""Train YOLO26n with only backbone layers 5-8 replaced by lightweight blocks.

Layers 0-4 keep the COCO-pretrained base weights (not random init), and layers
9-23 keep the pretrained SPPF/C2PSA/neck/head.

As with the MobileNetV3 variants, `model.train()` would rebuild the base
yolo26n.yaml and silently discard the custom layers, so a small custom
DetectionTrainer inserts the saved modules 5-8 back into the model before
loading the checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_OFFLINE", "1")

DEFAULTS = {
    "ghost_partial": {
        "template": "weights/yolo26n-ghost-partial.pt",
        "start": "weights/yolo26n-ghost-partial.pt",
    },
    "mbv3_partial": {
        "template": "weights/yolo26n-mobilenetv3-partial.pt",
        "start": "weights/yolo26n-mobilenetv3-partial.pt",
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["ghost_partial", "mbv3_partial"], required=True)
    ap.add_argument(
        "--weights",
        default=None,
        help="training start checkpoint; default = 80-class partial checkpoint",
    )
    ap.add_argument(
        "--template", default=None, help="partial checkpoint whose layers 5-8 define the architecture"
    )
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
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--warmup-epochs", type=float, default=None)
    args = ap.parse_args()
    if args.weights is None:
        args.weights = DEFAULTS[args.arch]["start"]
    if args.template is None:
        args.template = DEFAULTS[args.arch]["template"]

    import torch.multiprocessing as mp

    if "file_system" in mp.get_all_sharing_strategies():
        mp.set_sharing_strategy("file_system")
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel

    # The initial 80-class partial checkpoint is the architecture source.
    template_net = YOLO(str(ROOT / args.template)).model
    template_layers = [template_net.model[i] for i in range(5, 9)]
    template_types = [type(m).__name__ for m in template_layers]
    print(f"[info] architecture source: {args.template}; layers 5-8 = {template_types}", flush=True)

    class PartialTrainer(DetectionTrainer):
        arch = args.arch

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
            model = self.set_model_names_for_load(model)
            # Put the lightweight layers 5-8 back after DetectionModel rebuilt the base yaml.
            for k, idx in enumerate(range(5, 9)):
                old = model.model[idx]
                new = copy.deepcopy(template_layers[k])
                new.i = idx
                new.f = old.f
                new.type = f"{type(new).__module__}.{type(new).__name__}"
                new.np = sum(p.numel() for p in new.parameters())
                model.model[idx] = new
            if weights:
                model.load(weights)
            return model

    project = ROOT / "runs" / "mars20"
    t0 = time.perf_counter()
    print(
        f"[info] PARTIAL arch={args.arch} weights={args.weights} name={args.name} epochs={args.epochs} "
        f"imgsz={args.imgsz} batch={args.batch} fraction={args.fraction}",
        flush=True,
    )
    model = YOLO(str(ROOT / args.weights))
    loaded_types = [type(model.model.model[i]).__name__ for i in (0, 4, 5, 6, 7, 8)]
    print(f"[info] loaded topology at 0,4,5,6,7,8: {loaded_types}", flush=True)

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
        "trainer": PartialTrainer,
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
    vm = YOLO(str(best))
    topo = [type(vm.model.model[i]).__name__ for i in (0, 4, 5, 6, 7, 8, 16)]
    print("[info] saved-best topology (0,4,5,6,7,8,16):", topo, flush=True)
    expected_head = (
        ["GhostConv", "C3Ghost", "GhostConv", "C3Ghost"]
        if args.arch == "ghost_partial"
        else ["InvertedResidual"] * 4
    )
    if topo[0] != "Conv" or topo[1] != "C3k2" or topo[2:6] != expected_head:
        raise RuntimeError(f"partial topology lost in saved checkpoint: {topo}")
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
        "template": args.template,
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
