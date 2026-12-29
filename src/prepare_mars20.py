#!/usr/bin/env python3
"""Prepare the recorded MARS20 HBB split from the public training rows or a local cache."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "yubaiscat/MARS20"


def fetch(url):
    """Retry transient failures without writing temporary image URLs to disk."""
    if urlsplit(url).scheme != "https":
        raise ValueError("Expected an HTTPS source")
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "MARS20-data-preparation/1.0"})
            with urlopen(request, timeout=90) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 3:
                raise RuntimeError(f"Download failed ({type(exc).__name__})") from None
            time.sleep(2**attempt)


def public_rows():
    rows = []
    while True:
        query = urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "offset": len(rows),
                "length": 100,
            }
        )
        page = json.loads(fetch(f"{ROWS_API}?{query}"))
        if not page["rows"]:
            raise ValueError("Incomplete training metadata")
        rows.extend(record["row"] for record in page["rows"])
        print(f"Metadata: {len(rows)}/{page['num_rows_total']}", flush=True)
        if len(rows) >= page["num_rows_total"]:
            return rows


def make_split(rows, val_size=150, seed=42):
    """Original split algorithm. Output depends on the source row order."""
    rng = random.Random(seed)
    for _ in range(1000):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        val = set(indices[:val_size])
        if len({obj["plane_type"] for i in val for obj in rows[i]["objects"]}) == 20:
            return {
                "val_ids": [str(rows[i]["id"]) for i in sorted(val)],
                "train_ids": [str(row["id"]) for i, row in enumerate(rows) if i not in val],
            }
    raise RuntimeError("Could not form a 20-class validation set")


def yolo_labels(row, name_to_id):
    width, height = int(row["width"]), int(row["height"])
    lines = []
    for obj in row["objects"]:
        cls = name_to_id[obj["plane_type"]]
        b = obj["bbox"]
        x1, y1 = max(0.0, float(b["xmin"])), max(0.0, float(b["ymin"]))
        x2, y2 = min(width, float(b["xmax"])), min(height, float(b["ymax"]))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def validate_labels(labels, splits):
    counts = json.loads((DATA / "label_counts.json").read_text(encoding="utf-8"))
    for split, fraction in (("train", 0.25), ("val", 1.0)):
        pool = sorted(splits[f"{split}_ids"])
        selected = pool[: round(len(pool) * fraction)]
        ref = counts[split]
        if len(pool) != ref["pool_jpg"] or selected != ref["selected_ids"]:
            raise ValueError(f"{split}: image IDs differ from the archive")
        boxes, images = Counter(), Counter()
        for rid in selected:
            classes = [line.split()[0] for line in labels[rid]]
            boxes.update(classes)
            images.update(set(classes))
        if boxes != ref["boxes"] or images != ref["images_with_class"]:
            raise ValueError(f"{split}: label counts differ from the archive")
        print(f"{split}: pool={len(pool)}, selected={len(selected)}, boxes={sum(boxes.values())}")


def prepare_image(job):
    row, source, dest, offline = job
    expected = int(row["width"]), int(row["height"])

    def verify(image):
        with Image.open(image) as im:
            if im.size != expected:
                raise ValueError(f"Image dimensions differ for {dest.name}")
            im.verify()

    if dest.is_file():
        verify(dest)
        return
    if not source.is_file():
        if offline:
            raise FileNotFoundError(f"Missing cached image: {source.name}")
        content = fetch(row["image"]["src"])
        verify(BytesIO(content))
        tmp = source.with_suffix(".jpg.tmp")
        tmp.write_bytes(content)
        tmp.replace(source)
    else:
        verify(source)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--meta", type=Path, help="Cached JSON list of train rows. Default: public rows API"
    )
    parser.add_argument("--out", type=Path, default=DATA / "mars20_lite")
    parser.add_argument("--download-dir", type=Path, default=DATA / "raw/images")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-download", action="store_true", help="Require local metadata and images")
    parser.add_argument(
        "--check-only", action="store_true", help="Validate metadata without fetching images"
    )
    parser.add_argument(
        "--verify-split", action="store_true", help="Recompute the split from row order and seed 42"
    )
    args = parser.parse_args()
    if args.skip_download and args.meta is None:
        parser.error("--skip-download requires --meta")
    rows = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta else public_rows()
    splits = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    records = {str(r["id"]): r for r in rows}
    ids = splits["train_ids"] + splits["val_ids"]
    if not all(rid.isdecimal() for rid in ids):
        raise ValueError("Image IDs must be decimal numbers")
    if len(rows) != len(ids) or len(set(ids)) != len(ids) or set(ids) != records.keys():
        raise ValueError("MARS20 train IDs differ from the archived split")
    if args.verify_split and make_split(rows) != splits:
        raise ValueError("Row order does not reproduce the archived split")
    config = yaml.safe_load((DATA / "mars20_lite.yaml").read_text(encoding="utf-8"))
    names = {name: i for i, name in config["names"].items()}
    labels = {rid: yolo_labels(records[rid], names) for rid in ids}
    validate_labels(labels, splits)
    if args.check_only:
        return

    out = args.out.resolve()
    args.download_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split in ("train", "val"):
        images_dir, labels_dir = out / "images" / split, out / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        wanted = set(splits[f"{split}_ids"])
        if any(
            f.suffix.lower() != ".jpg" or f.stem not in wanted
            for f in images_dir.iterdir()
            if f.is_file()
        ):
            raise ValueError(f"Unexpected files in {images_dir}. Use a clean output directory.")
        for rid in splits[f"{split}_ids"]:
            image = f"{rid}.jpg"
            jobs.append(
                (records[rid], args.download_dir / image, images_dir / image, args.skip_download)
            )
            (labels_dir / f"{rid}.txt").write_text(
                "\n".join(labels[rid]), encoding="utf-8", newline="\n"
            )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, _ in enumerate(pool.map(prepare_image, jobs), start=1):
            if n % 200 == 0 or n == len(jobs):
                print(f"Images: {n}/{len(jobs)}", flush=True)

    # An omitted path resolves relative to the generated YAML file.
    config.pop("path", None)
    target = out / "mars20_lite.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Ready: {target}")


if __name__ == "__main__":
    main()
