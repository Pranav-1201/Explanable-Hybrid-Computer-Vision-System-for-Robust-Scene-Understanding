"""ML4: fit the in-browser model's confidence scale and review threshold.

    <python with numpy> evaluation/calibrate_zero_shot.py --emb D:/EHCV-spike/out

Reads quantised SigLIP image embeddings (img_siglip_quant_{dev,test,field}.npz, made
by the Phase 1 spike) and the label vectors the site ships (site/data/presets.bin).
The scale and the threshold are fitted on `dev` (536 MIT training images) only;
`test` and `field` are for reporting (CONSTRAINTS #5). Writes
site/js/core/calibration.mjs and reports/zero_shot_calibration.json.
"""
import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGET_PRECISION = 0.95  # of the photos sorted without review, on dev


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(min(1, c + h), 3)]


def probs(sim, scale):
    z = sim * scale
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def nll(sim, y, scale):
    return float(-np.log(np.maximum(probs(sim, scale)[np.arange(len(y)), y], 1e-12)).mean())


def ece(conf, right, bins=10):
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(conf[b == i].mean() - right[b == i].mean()) for i in range(bins) if (b == i).any()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(ROOT, "site", "data", "presets.json"), encoding="utf-8"))
    n = len(meta["sets"][0]["labels"])
    assert meta["sets"][0]["id"] == "rooms" and n == 67
    labels = np.fromfile(os.path.join(ROOT, "site", "data", "presets.bin"), np.float32).reshape(-1, 768)[:n]
    data = {}
    for split, size in (("dev", 536), ("test", 1340), ("field", 68)):
        d = np.load(os.path.join(args.emb, f"img_siglip_quant_{split}.npz"))
        keep = d["labels"] >= 0
        assert keep.sum() == size, (split, keep.sum())
        data[split] = (d["emb"][keep] @ labels.T, d["labels"][keep])

    sim, y = data["dev"]
    grid = np.arange(10, 400, 1.0)
    scale = float(grid[np.argmin([nll(sim, y, s) for s in grid])])
    assert grid[0] < scale < grid[-1], "best scale sits on the edge of the grid"
    p = probs(sim, scale)
    conf, right = p.max(1), p.argmax(1) == y
    # Lowest threshold at which dev precision reaches the target from there upwards.
    ts = np.arange(0.05, 0.99, 0.01)
    ok = [right[conf >= t].mean() >= TARGET_PRECISION for t in ts]
    first = next(i for i in range(len(ts)) if all(ok[i:]))
    threshold = round(float(ts[first]), 2)

    report = {"scale": scale, "threshold": threshold, "fitted_on": "dev (536 MIT training images)", "splits": {}}
    for split, (sim, y) in data.items():
        p = probs(sim, scale)
        conf, right = p.max(1), p.argmax(1) == y
        s = conf >= threshold
        report["splits"][split] = {
            "photos": len(y), "right": int(right.sum()), "top1": round(float(right.mean()), 4), "top1_ci95": wilson(int(right.sum()), len(y)),
            "ece": round(ece(conf, right), 4), "mean_confidence": round(float(conf.mean()), 4),
            "sorted": int(s.sum()), "sorted_right": int(right[s].sum()), "sorted_precision": round(float(right[s].mean()), 4),
            "sorted_precision_ci95": wilson(int(right[s].sum()), int(s.sum())), "review": int((~s).sum()),
            "review_would_be_wrong": int((~right[~s]).sum())}
        print(split, report["splits"][split])
    print("scale", scale, "threshold", threshold)
    json.dump(report, open(os.path.join(ROOT, "reports", "zero_shot_calibration.json"), "w"), indent=2)
    with open(os.path.join(ROOT, "site", "js", "core", "calibration.mjs"), "w", encoding="utf-8", newline="\n") as f:
        f.write("// Written by evaluation/calibrate_zero_shot.py. Do not edit by hand.\n"
                "// Fitted on 67 room labels. With other label sets the confidence is only a guide.\n"
                f"export const SCALE = {scale:g};\nexport const THRESHOLD = {threshold:g};\n")


if __name__ == "__main__":
    main()
