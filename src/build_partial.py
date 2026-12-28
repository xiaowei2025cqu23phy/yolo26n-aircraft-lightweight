#!/usr/bin/env python3
"""Build partial-lightweight YOLO26n variants.

Keep the pretrained COCO layers 0-4 (stem + P3 stage) unchanged, and take only
layers 5-8 (P4/P5 stages) from the full GhostNet or MobileNetV3 variant.  This
tests whether the large accuracy drop of the full replacement was mostly caused
by replacing the shallow pretrained features.

The new partial checkpoints still store the base yolo26n.yaml; the special
finetune_partial.py trainer is therefore required for training (otherwise
Ultralytics would rebuild the unmodified base architecture).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parents[1]


def layer_type(m):
    return f"{type(m).__module__}.{type(m).__name__}"


def main():
    base_path = ROOT / "weights" / "yolo26n.pt"
    sources = {
        "ghost_partial": ROOT / "weights" / "yolo26n-ghost.pt",
        "mbv3_partial": ROOT / "weights" / "yolo26n-mobilenetv3.pt",
    }
    out_names = {
        "ghost_partial": "yolo26n-ghost-partial.pt",
        "mbv3_partial": "yolo26n-mobilenetv3-partial.pt",
    }

    (ROOT / "runs").mkdir(exist_ok=True)
    for kind, src in sources.items():
        t0 = time.time()
        base = YOLO(str(base_path)).model
        full = YOLO(str(src)).model
        base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
        base_params = sum(p.numel() for p in base.parameters())
        # keep the pretrained base layers 0-4, take the lightweight layers 5-8
        for i in range(5, 9):
            old = base.model[i]
            new = copy.deepcopy(full.model[i])
            new.i = i
            new.f = old.f
            new.type = layer_type(new)
            new.np = sum(p.numel() for p in new.parameters())
            base.model[i] = new

        params = sum(p.numel() for p in base.parameters())
        # verify that layers 0-4 really kept the base weights bit-for-bit
        same = all(
            k in base_sd and torch.equal(v.detach().cpu(), base_sd[k])
            for k, v in base.state_dict().items()
            if k.startswith(tuple(f"model.{i}." for i in range(5)))
        )
        if not same:
            raise RuntimeError("Pretrained layers 0-4 changed")
        base.eval()
        with torch.inference_mode():
            y = base(torch.zeros(1, 3, 640, 640))
        if isinstance(y, (tuple, list)):
            out_shapes = [tuple(t.shape) if hasattr(t, "shape") else None for t in y]
        else:
            out_shapes = [tuple(y.shape)]
        flops = float(get_flops(base, imgsz=640))

        out = ROOT / "weights" / out_names[kind]
        ckpt = {
            "model": base,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": f"custom-yolo26n-{kind}",
            "epoch": -1,
            "best_fitness": None,
            "train_args": {},
            "train_metrics": {},
            "train_results": {},
        }
        torch.save(ckpt, out)
        spec = {
            "kind": kind,
            "base": "weights/yolo26n.pt",
            "source_full_variant": str(src.relative_to(ROOT)),
            "out": str(out.relative_to(ROOT)),
            "params": params,
            "params_base": base_params,
            "params_delta_pct": round((params / base_params - 1) * 100, 3),
            "flops_g": flops,
            "layers_0_4_identical_to_base": bool(same),
            "layer_types_0_10": [type(m).__name__ for m in base.model[:11]],
            "layer_params_0_10": [sum(p.numel() for p in m.parameters()) for m in base.model[:11]],
            "out_shapes": out_shapes,
            "elapsed_s": round(time.time() - t0, 1),
            "note": "layers 0-4 keep base COCO weights; layers 5-8 come from full lightweight variant at build time; layers 9-23 keep base COCO weights. Needs finetune_partial.py.",
        }
        meta = ROOT / "runs" / f"yolo26n-{kind}_build.json"
        meta.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(spec, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
