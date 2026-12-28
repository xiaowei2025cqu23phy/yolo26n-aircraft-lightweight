#!/usr/bin/env python3
"""Add CBAM attention to the three P3/P4/P5 feature maps that feed the detection head.

The original layer (e.g. a C3k2 neck block) is retained inside nn.Sequential and the
pretrained weights are therefore preserved. Only the three neck-output layers 16, 19
and 22 of YOLO26n are wrapped; the replacement is shape-preserving.

Usage:
    python src/add_cbam.py --src weights/yolo26n-mobilenetv3.pt \
        --out weights/yolo26n-mobilenetv3-cbam.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.modules import CBAM
from ultralytics.utils.torch_utils import get_flops

LAYERS = (16, 19, 22)  # P3, P4, P5 neck outputs used by the Detect head in YOLO26n


def _capture_channels(net: nn.Module, indices, imgsz: int = 640):
    channels = {}
    hooks = []
    for idx in indices:

        def hook(_m, _i, out, idx=idx):
            channels[idx] = int(out.shape[1])

        hooks.append(net.model[idx].register_forward_hook(hook))
    net.eval()
    with torch.inference_mode():
        net(torch.zeros(1, 3, imgsz, imgsz))
    for h in hooks:
        h.remove()
    return channels


def add_cbam(net: nn.Module, indices=LAYERS, imgsz: int = 640):
    channels = _capture_channels(net, indices, imgsz)
    added = {}
    for idx in indices:
        old = net.model[idx]
        c = channels[idx]
        att = CBAM(c)
        wrapper = nn.Sequential(old, att)
        wrapper.i = old.i
        wrapper.f = old.f
        wrapper.type = f"Sequential({type(old).__name__}+CBAM({c}))"
        wrapper.np = sum(p.numel() for p in wrapper.parameters())
        net.model[idx] = wrapper
        added[idx] = {
            "channels": c,
            "old_type": type(old).__name__,
            "cbam_params": sum(p.numel() for p in att.parameters()),
        }
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    m = YOLO(args.src)
    net = m.model
    base_params = sum(p.numel() for p in net.parameters())
    base_flops = float(get_flops(net, imgsz=args.imgsz))
    added = add_cbam(net, LAYERS, args.imgsz)
    net.requires_grad_(True).eval()
    params = sum(p.numel() for p in net.parameters())
    flops = float(get_flops(net, imgsz=args.imgsz))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": net,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": "custom-yolo26n-cbam",
            "epoch": -1,
            "best_fitness": None,
            "train_args": {},
            "train_metrics": {},
            "train_results": {},
        },
        args.out,
    )
    meta_path = Path(args.meta or (Path("runs") / (Path(args.out).stem + "_build.json")))
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "src": args.src,
        "seed": args.seed,
        "out": args.out,
        "params_before": base_params,
        "params_after": params,
        "params_delta_pct": round((params / base_params - 1) * 100, 3),
        "flops_before_g": base_flops,
        "flops_after_g": flops,
        "flops_delta_pct": round((flops / base_flops - 1) * 100, 3),
        "added": added,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
