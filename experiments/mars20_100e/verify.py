#!/usr/bin/env python3
"""Cross-check the public experiment records using only the Python standard library."""

import csv
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
METRICS = ("precision", "recall", "mAP50", "mAP50_95")


def records(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(filename):
    return json.loads((HERE / filename).read_text(encoding="utf-8"), parse_float=Decimal)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    split = load(DATA / "splits.json")
    counts = load(DATA / "label_counts.json")
    train, val = sorted(split["train_ids"]), sorted(split["val_ids"])
    check(len(train) == 2413 and len(val) == 150 and len(set(train + val)) == 2563, "Split IDs")
    check(train[: round(len(train) * 0.25)] == counts["train"]["selected_ids"], "Training subset")
    check(val == counts["val"]["selected_ids"], "Validation subset")
    for name, n in (("train", 3320), ("val", 930)):
        check(sum(counts[name]["boxes"].values()) == n, f"{name}: boxes")

    summary = records("overnight_100e_summary.csv")
    runs = {s["run"] for s in summary}
    check(len(runs) == len(summary) == 6, "Expected six distinct runs")
    pred = load("diagnostics/predictions_100e.json")
    labels = pred["classes"]
    check(len(labels) == 20 and sorted(pred["images"]) == val, "Prediction coverage")
    check(all(set(rec["models"]) == runs for rec in pred["images"].values()), "Missing predictions")
    matrices = load("diagnostics/confusions_100e.json")["models"]
    totals = {r["run"]: r for r in records("diagnostics/confusion_counts.csv")}
    per_class = records("per_class_comparison.csv")
    check(len(per_class) == 120, "Expected 6 × 20 class records")
    metrics = {}

    for s in summary:
        run = s["run"]
        result = load(s["source_json"])
        check(result["run"] == run and result["epochs"] == 100, f"{run}: training run")
        check(
            (result["seed"], result["fraction"], result["amp"]) == (0, Decimal("0.25"), False),
            f"{run}: training settings",
        )
        history = records(s["source_csv"])
        check([int(r["epoch"]) for r in history] == list(range(1, 101)), f"{run}: missing epoch")
        peak = max(history, key=lambda row: Decimal(row["metrics/mAP50-95(B)"]))
        check(int(peak["epoch"]) == int(s["best_epoch"]), f"{run}: peak epoch")
        m = metrics[run] = result["metrics"]
        check(all(m[k] == Decimal(s[k]) for k in METRICS), f"{run}: final metrics")
        ap = m["per_class_mAP50"]
        check(set(ap) == set(labels.values()), f"{run}: class names")
        check(abs(sum(ap.values()) / 20 - m["mAP50"]) <= Decimal("0.0001"), f"{run}: mean AP")
        rows = [r for r in per_class if r["run"] == run]
        check({r["class_id"] for r in rows} == set(labels), f"{run}: class IDs")
        for r in rows:
            idx = r["class_id"]
            check(
                r["class"] == labels[idx] and Decimal(r["AP50_100e"]) == ap[labels[idx]],
                f"{run}: AP50 for {idx}",
            )
            for part in ("train", "val"):
                check(int(r[f"{part}_boxes"]) == counts[part]["boxes"][idx], f"{run}: class counts")

        mat = matrices[run]["matrix"]
        check(len(mat) == 21 and all(len(row) == 21 for row in mat), f"{run}: matrix shape")
        check(
            all(sum(row[i] for row in mat) == counts["val"]["boxes"][str(i)] for i in range(20)),
            f"{run}: matrix column totals",
        )
        ok = sum(mat[i][i] for i in range(20))
        wrong = sum(sum(row[:-1]) for row in mat[:-1]) - ok
        missed, extra = sum(mat[-1][:-1]), sum(row[-1] for row in mat[:-1])
        expected = tuple(
            int(totals[run][k]) for k in ("correct", "wrong_class", "missed", "background_fp")
        )
        check((ok, wrong, missed, extra) == expected and ok + wrong + missed == 930, f"{run}: matching")
        print(f"{run:21} mAP50={m['mAP50']:.4f}  mAP50-95={m['mAP50_95']:.4f}  OK")

    for row in records("model_contrasts.csv"):
        a, b = metrics[row["lhs"]], metrics[row["rhs"]]
        for key in METRICS:
            check((a[key] - b[key]) * 100 == Decimal(row[f"delta_{key}_pp"]), row["comparison"])
    for row in records("class_contrasts.csv"):
        a, b = (metrics[row[k]]["per_class_mAP50"][row["class"]] for k in ("lhs", "rhs"))
        check((a - b) * 100 == Decimal(row["delta_AP50_pp"]), row["comparison"])
    print("OK: 603 train / 150 val, 600 epochs, 120 class APs, 6 matrices and all comparisons")


if __name__ == "__main__":
    main()
