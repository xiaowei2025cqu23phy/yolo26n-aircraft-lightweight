#!/usr/bin/env python3
"""Build a YOLO26n variant whose backbone is replaced by MobileNetV3-style blocks.

The replacement keeps the layer indices and the output channels of the three
feature maps feeding subsequent stages, so the original SPPF, C2PSA, neck and detection head (and their pretrained
weights) can be reused unchanged.

Backbone slots (same as YOLO26n-n: 640 input):
    index  output stride  output channels
    0      2              16
    1      4              24
    2      4              32
    3      8              48
    4      8              128   <- P3 fed to the neck
    5      16             96
    6      16             128   <- P4 fed to the neck
    7      32             192
    8      32             256
    9      SPPF   (kept, pretrained)
    10     C2PSA  (kept, pretrained)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torchvision.models.mobilenetv3 import InvertedResidual, InvertedResidualConfig
from torchvision.ops.misc import Conv2dNormActivation
from ultralytics import YOLO


def _stage(in_c: int, exp_c: int, out_c: int, stride: int, k: int = 3, use_se: bool = False):
    cnf = InvertedResidualConfig(
        input_channels=in_c,
        kernel=k,
        expanded_channels=exp_c,
        out_channels=out_c,
        use_se=use_se,
        activation="HS",
        stride=stride,
        dilation=1,
        width_mult=1.0,
    )
    return InvertedResidual(cnf, nn.BatchNorm2d)


def build_backbone_slots():
    """Return nine modules matching YOLO26n's nine pre-SPPF backbone slots."""
    return [
        # Narrow MobileNetV3-style schedule tuned for the n-scale YOLO26 budget.
        # 0: P1/2, 3 -> 16 (torchvision MobileNetV3 stem)
        Conv2dNormActivation(
            3,
            16,
            kernel_size=3,
            stride=2,
            norm_layer=nn.BatchNorm2d,
            activation_layer=nn.Hardswish,
        ),
        # 1: P2/4, 16 -> 24
        _stage(16, 32, 24, 2, k=3, use_se=False),
        # 2: P2, 24 -> 32 (channel expansion at stride 4)
        _stage(24, 48, 32, 1, k=3, use_se=False),
        # 3: P3/8, 32 -> 48
        _stage(32, 96, 48, 2, k=5, use_se=False),
        # 4: P3/8, 48 -> 128 (neck uses this output; 1x1 projection is inside the block)
        _stage(48, 96, 128, 1, k=3, use_se=True),
        # 5: P4/16, 128 -> 96
        _stage(128, 128, 96, 2, k=3, use_se=False),
        # 6: P4/16, 96 -> 128 (neck uses this output)
        _stage(96, 192, 128, 1, k=3, use_se=True),
        # 7: P5/32, 128 -> 192
        _stage(128, 256, 192, 2, k=3, use_se=False),
        # 8: P5/32, 192 -> 256
        _stage(192, 256, 256, 1, k=3, use_se=True),
    ]


def replace_backbone(net: nn.Module):
    """Replace net.model[0:9] in-place with MobileNetV3-style slots."""
    modules = build_backbone_slots()
    for i, new in enumerate(modules):
        old = net.model[i]
        new.i = old.i
        new.f = old.f
        new.type = f"{type(new).__module__}.{type(new).__name__}"
        new.np = sum(p.numel() for p in new.parameters())
        net.model[i] = new
    return net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="weights/yolo26n.pt")
    ap.add_argument("--out", default="weights/yolo26n-mobilenetv3.pt")
    ap.add_argument("--meta", default="runs/yolo26n-mobilenetv3_build.json")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    base = YOLO(args.base)
    net = base.model
    original_params = sum(p.numel() for p in net.parameters())
    replace_backbone(net)
    net.requires_grad_(True)
    net.eval()
    params = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # Verify forward shape on CPU.
    with torch.inference_mode():
        y = net(torch.zeros(1, 3, args.imgsz, args.imgsz))
    if isinstance(y, (tuple, list)):
        out_shapes = [tuple(t.shape) if hasattr(t, "shape") else None for t in y]
    else:
        out_shapes = [tuple(y.shape)]

    try:
        from ultralytics.utils.torch_utils import get_flops

        flops = float(get_flops(net, imgsz=args.imgsz))
    except (ImportError, RuntimeError, ValueError) as e:
        flops = None
        print("[warn] get_flops failed:", e)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Standard Ultralytics-style checkpoint dictionary. The model object is a
    # DetectionModel whose backbone modules are torchvision MobileNetV3 blocks.
    ckpt = {
        "model": net,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "custom-yolo26n-mobilenetv3-backbone",
        "epoch": -1,
        "best_fitness": None,
        "train_args": {},
        "train_metrics": {},
        "train_results": {},
    }
    torch.save(ckpt, out)

    spec = {
        "base": args.base,
        "out": str(out),
        "seed": args.seed,
        "imgsz_checked": args.imgsz,
        "params_original": original_params,
        "params": params,
        "params_delta_pct": round((params / original_params - 1) * 100, 3),
        "params_trainable": trainable,
        "flops_g": flops,
        "out_shapes": out_shapes,
        "elapsed_s": round(time.time() - t0, 2),
        "backbone": [
            "Conv2dNormActivation(3->16,k3,s2,HS)",
            "InvertedResidual(16->24,exp32,k3,s2)",
            "InvertedResidual(24->32,exp48,k3,s1)",
            "InvertedResidual(32->48,exp96,k5,s2)",
            "InvertedResidual(48->128,exp96,k3,s1,SE) [P3]",
            "InvertedResidual(128->96,exp128,k3,s2)",
            "InvertedResidual(96->128,exp192,k3,s1,SE) [P4]",
            "InvertedResidual(128->192,exp256,k3,s2)",
            "InvertedResidual(192->256,exp256,k3,s1,SE) [P5]",
        ],
    }
    meta = Path(args.meta)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(spec, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
