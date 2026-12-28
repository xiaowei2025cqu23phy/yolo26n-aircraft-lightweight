#!/usr/bin/env python3
"""Visualize P3/P4/P5 downsampled feature maps from the saved MARS20 100-epoch checkpoints.

Runs on CPU. The left column shows the selected validation image at 640; the other three columns are
overlays of channel-averaged |activation| at backbone outputs 4/6/8 (strides
8/16/32, tensor shapes 80x80, 40x40, 20x20 for 640 input).
Each map is scaled by its own 1st--99.5th percentile so the spatial pattern is
visible; stats (tensor shape, mean, std) are recorded separately.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "featuremaps_100e"
IMG_ID = os.environ.get("FEATURE_IMG_ID", "1106")
IMG = ROOT / f"data/mars20_lite/images/val/{IMG_ID}.jpg"
LAB = ROOT / f"data/mars20_lite/labels/val/{IMG_ID}.txt"


MODELS = {
    "baseline": ("YOLO26n baseline", ROOT / "runs/mars20/base_m100/weights/best.pt"),
    "ghost": ("GhostNet 0-8", ROOT / "runs/mars20/ghost_m100/weights/best.pt"),
    "mbv3": ("MobileNetV3 0-8", ROOT / "runs/mars20/mbv3_m100/weights/best.pt"),
    "mbv3_cbam": ("MobileNetV3 0-8 + CBAM", ROOT / "runs/mars20/mbv3_cbam_m100/weights/best.pt"),
    "ghost_partial": ("GhostNet 5-8", ROOT / "runs/mars20/ghost_partial_m100/weights/best.pt"),
    "mbv3_partial": ("MobileNetV3 5-8", ROOT / "runs/mars20/mbv3_partial_m100/weights/best.pt"),
}
LAYERS = [4, 6, 8]
COLS = ["Input + GT", "P3 / 8\n80x80", "P4 / 16\n40x40", "P5 / 32\n20x20"]


def load_image():
    im = Image.open(IMG).convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
    base = np.asarray(im).copy()
    draw = ImageDraw.Draw(im)
    for ln in LAB.read_text().splitlines():
        p = ln.split()
        if len(p) != 5:
            continue
        _, xc, yc, w, h = p
        xc, yc, w, h = map(float, (xc, yc, w, h))
        x1, y1 = (xc - w / 2) * 640, (yc - h / 2) * 640
        x2, y2 = (xc + w / 2) * 640, (yc + h / 2) * 640
        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255), width=2)
    return im, base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    im, base = load_image()
    x = torch.from_numpy(base.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    stats = {}
    maps = {}
    for key, (label, path) in MODELS.items():
        print("loading", key, path, flush=True)
        assert path.exists(), path
        net = YOLO(str(path)).model
        net = net.to("cpu").float().eval()
        caps = {}
        hooks = []
        for idx in LAYERS:

            def hook(_mod, _inp, out, idx=idx, caps=caps):
                if isinstance(out, (tuple, list)):
                    out = out[0]
                caps[idx] = out.detach().cpu()

            hooks.append(net.model[idx].register_forward_hook(hook))
        with torch.inference_mode():
            _ = net(x)
        for h in hooks:
            h.remove()
        stats[key] = {"label": label, "maps": {}}
        for idx in LAYERS:
            t = caps[idx]
            a = t[0].abs().mean(0).numpy()
            stats[key]["maps"][str(idx)] = {
                "shape": list(t.shape),
                "mean_abs": float(t.abs().mean()),
                "std_abs": float(t.abs().std()),
                "max_abs": float(t.abs().max()),
            }
            maps[(key, idx)] = a
        del net
        print(key, {k: v["shape"] for k, v in stats[key]["maps"].items()}, flush=True)

    (OUT / f"featuremap_stats_{IMG_ID}.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def make_fig(keys, name, title):
        rows = len(keys)
        fig, axs = plt.subplots(rows, 4, figsize=(13.2, 3.35 * rows + 0.6), dpi=170)
        if rows == 1:
            axs = axs[None, :]
        for r, key in enumerate(keys):
            label = MODELS[key][0]
            axs[r, 0].imshow(np.asarray(im))
            axs[r, 0].set_ylabel(label, fontsize=13, labelpad=8)
            for c, idx in enumerate(LAYERS, start=1):
                a = maps[(key, idx)]
                lo, hi = np.percentile(a, [1, 99.5])
                if hi <= lo:
                    hi = lo + 1e-12
                heat = np.clip((a - lo) / (hi - lo), 0, 1)
                # display heatmap at the original image size
                heat_img = Image.fromarray((heat * 255).astype("uint8")).resize(
                    (640, 640), Image.Resampling.BICUBIC
                )
                axs[r, c].imshow(np.asarray(im) / 255.0)
                axs[r, c].imshow(np.asarray(heat_img) / 255.0, cmap="inferno", alpha=0.58)
            for c in range(4):
                axs[r, c].set_xticks([])
                axs[r, c].set_yticks([])
                for sp in axs[r, c].spines.values():
                    sp.set_visible(False)
        for c in range(4):
            axs[0, c].set_title(COLS[c], fontsize=13, pad=8)
        fig.suptitle(f"{title} (MARS20 val {IMG_ID})", fontsize=15, y=0.995)
        fig.text(
            0.5,
            0.012,
            f"MARS20 val image {IMG_ID}, 640x640; channel-mean |activation|; each map scaled by its own 1st-99.5th percentile. GT boxes drawn in white.",
            ha="center",
            fontsize=9.5,
        )
        plt.tight_layout(rect=(0, 0.035, 1, 0.98))
        suffix = "" if IMG_ID == "1106" else "_" + IMG_ID
        path = OUT / (name.rsplit(".", 1)[0] + suffix + ".png")
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("saved", path, flush=True)

    make_fig(
        ["baseline", "ghost", "mbv3"],
        "featuremaps_full.png",
        "Downsampled backbone feature maps after 100 epochs - full replacement",
    )
    make_fig(
        ["baseline", "ghost_partial", "mbv3_partial"],
        "featuremaps_partial.png",
        "Downsampled backbone feature maps after 100 epochs - partial replacement",
    )
    make_fig(
        ["baseline", "mbv3", "mbv3_cbam"],
        "featuremaps_cbam.png",
        "Downsampled backbone feature maps after 100 epochs - CBAM variant",
    )


if __name__ == "__main__":
    main()
