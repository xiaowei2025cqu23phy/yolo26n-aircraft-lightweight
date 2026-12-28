#!/usr/bin/env python3
"""Build the 80-class Ghost variant and transfer matching YOLO26n state entries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="weights/yolo26n.pt")
    parser.add_argument("--out", type=Path, default=Path("weights/yolo26n-ghost.pt"))
    parser.add_argument("--meta", type=Path, default=Path("runs/yolo26n-ghost_build.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    base = YOLO(args.base).model
    net = YOLO(str(Path(__file__).with_name("yolo26n-ghost.yaml")), task="detect").model
    # The archived build records 540 / 750 matching tensors, including buffers.
    if len(base.model) != 24 or len(net.model) != 24:
        raise RuntimeError("Expected the 24-layer YOLO26n layout")
    source, target = base.state_dict(), net.state_dict()
    compatible = {k: v for k, v in source.items() if k in target and target[k].shape == v.shape}
    transferred = len(compatible)
    if (transferred, len(target)) != (540, 750):
        raise RuntimeError("Unexpected Ghost state layout. Check the base weights and package version.")
    net.load_state_dict(compatible, strict=False)
    net.requires_grad_(True).eval()
    with torch.inference_mode():
        net(torch.zeros(1, 3, 640, 640))

    params = sum(p.numel() for p in net.parameters())
    original = sum(p.numel() for p in base.parameters())
    summary = {
        "base": args.base,
        "out": str(args.out),
        "seed": args.seed,
        "params_original": original,
        "params": params,
        "params_delta_pct": round(100 * (params / original - 1), 3),
        "params_trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "flops_g": float(get_flops(net, imgsz=640)),
        "transferred_keys": transferred,
        "total_keys": len(net.state_dict()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net, "epoch": -1, "train_args": {}}, args.out)
    args.meta.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
