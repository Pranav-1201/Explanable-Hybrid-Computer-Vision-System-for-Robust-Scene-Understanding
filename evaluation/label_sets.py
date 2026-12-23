"""ML7: how good are the built-in label sets on photos from Wikimedia Commons?

    venv\\Scripts\\python.exe evaluation/label_sets.py --emb D:/EHCV-spike/field2/emb.npz [--probe weights.npz]

evaluation/commons_photos.csv lists each photo (page, licence, set, label). An AI
assistant gave the labels by looking, before any prediction was run; no person has
checked them yet. The photos are not in the
repository; --emb holds their image vectors from the browser model, in the same order.
Nothing is tuned here. Writes reports/label_sets.json.
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_zero_shot import probs, wilson  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALE, THRESHOLD = 111, 0.82   # site/js/core/calibration.mjs


def summary(pred, conf, ok, y, threshold):
    keep = ok & (conf >= threshold)
    n, right = int(keep.sum()), int((pred[keep] == y[keep]).sum())
    total = int((pred == y).sum())
    return {"photos": len(y), "right": total, "accuracy": round(total / len(y), 3), "interval": wilson(total, len(y)),
            "sorted": n, "sorted_right": right, "sorted_wrong": n - right,
            "sorted_interval": wilson(right, n) if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--probe", help="weights from rooms_probe.py --save, compared on the rooms photos")
    args = ap.parse_args()
    with open(os.path.join(ROOT, "evaluation", "commons_photos.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    emb = np.load(args.emb)["emb"]
    assert len(emb) == len(rows), (len(emb), len(rows))
    sets = json.load(open(os.path.join(ROOT, "site", "data", "presets.json"), encoding="utf-8"))["sets"]
    vectors = np.fromfile(os.path.join(ROOT, "site", "data", "presets.bin"), np.float32).reshape(-1, 768)
    report, at = {}, 0
    for s in sets:
        names, v = s["labels"], vectors[at:at + len(s["labels"])]
        at += len(names)
        pick = [i for i, r in enumerate(rows) if r["set"] == s["id"]]
        if not pick:
            continue
        y = np.array([names.index(rows[i]["label"]) for i in pick])
        p = probs(emb[pick] @ v.T, SCALE)
        pred, everything = p.argmax(1), np.ones(len(y), bool)
        entry = {"by_confidence": summary(pred, p.max(1), everything, y, THRESHOLD)}
        entry["all_go_to_review"] = bool(s.get("reviewAll"))  # "sorted" is then what confidence alone would do
        entry["by_label"] = {names[k]: [int((pred[y == k] == k).sum()), int((y == k).sum())] for k in sorted(set(y))}
        entry["mistakes"] = [f"{names[a]} -> {names[b]}: {n}" for (a, b), n in
                             collections.Counter((a, b) for a, b in zip(y, pred) if a != b).most_common(12)]
        if s["id"] == "rooms" and args.probe:
            w = np.load(args.probe)
            z = emb[pick] @ w["w"].T + w["b"]
            q = np.exp(z - z.max(1, keepdims=True))
            q /= q.sum(1, keepdims=True)
            entry["second_opinion"] = summary(q.argmax(1), q.max(1), everything, y, float(w["threshold"]))
        report[s["id"]] = entry
        print(s["id"], json.dumps(entry, indent=1))
    with open(os.path.join(ROOT, "reports", "label_sets.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
