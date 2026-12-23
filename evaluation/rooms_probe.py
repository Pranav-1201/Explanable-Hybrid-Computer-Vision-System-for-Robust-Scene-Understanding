"""Second opinion for the Rooms set, trained on the image vectors the page already computes.

    venv\\Scripts\\python.exe evaluation/rooms_probe.py --emb D:/EHCV-spike/out

A logistic regression on the browser model's image vectors (MIT training images, 67 rooms).
It needs no second model download, only about 100 KB of weights. Regularisation, sorting
rule and threshold are chosen on `dev`; `test` and `field` are reported only
(CONSTRAINTS #5). Writes reports/rooms_probe.json; --save also keeps the weights.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_zero_shot import probs, wilson  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALE, ZERO_SHOT_THRESHOLD = 111, 0.82   # site/js/core/calibration.mjs
TARGET = 0.96                            # share right among the photos sorted, on dev
DUPLICATE = 0.95                         # cosine similarity; a near copy must not sit on both sides


def read(folder, split):
    d = np.load(os.path.join(folder, f"img_siglip_quant_{split}.npz"))
    keep = d["labels"] >= 0
    return d["emb"][keep].astype(np.float32), d["labels"][keep]


def outcome(sorted_, pred, y):
    n, right = int(sorted_.sum()), int((pred[sorted_] == y[sorted_]).sum())
    return {"photos": len(y), "sorted": n, "right": right, "wrong": n - right,
            "precision": round(right / max(n, 1), 4), "interval": wilson(right, max(n, 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--save", help="write the weights here (npz)")
    args = ap.parse_args()
    labels = np.fromfile(os.path.join(ROOT, "site", "data", "presets.bin"), np.float32).reshape(-1, 768)[:67]
    X, y = read(args.emb, "train")
    data = {s: read(args.emb, s) for s in ("dev", "test", "field")}
    assert (len(data["dev"][1]), len(data["test"][1]), len(data["field"][1])) == (536, 1340, 68)
    near = np.maximum((X @ data["dev"][0].T).max(1), (X @ data["test"][0].T).max(1)) >= DUPLICATE
    print(f"{len(y)} training images, {int(near.sum())} removed as near copies of dev or test")
    X, y = X[~near], y[~near]
    zero = {s: probs(e @ labels.T, SCALE) for s, (e, _) in data.items()}

    def rules(clf, split):
        """name -> (label, confidence, may it be sorted at all)"""
        z, p = zero[split], clf.predict_proba(data[split][0])
        zi, pi = z.argmax(1), p.argmax(1)
        return {"agreement": (zi, z.max(1), zi == pi), "probe": (pi, p.max(1), np.ones(len(pi), bool))}

    best = None
    for C in (1, 3, 10, 30, 100):
        clf = LogisticRegression(C=C, max_iter=400).fit(X, y)
        assert (clf.classes_ == np.arange(67)).all()
        for name, (pred, conf, ok) in rules(clf, "dev").items():
            for t in np.arange(0.05, 0.99, 0.01):
                r = outcome(ok & (conf >= t), pred, data["dev"][1])
                if r["precision"] >= TARGET and (best is None or r["sorted"] > best[0]["sorted"]):
                    best = (r, C, name, round(float(t), 2), clf)
        print("C", C, "best so far on dev:", best and (best[1:4], best[0]["sorted"], best[0]["wrong"]), flush=True)
    dev, C, name, t, clf = best
    report = {"training_images": int(len(y)), "near_copies_removed": int(near.sum()),
              "chosen_on_dev": {"C": C, "rule": name, "threshold": t}, "dev": dev}
    for s in ("dev", "test", "field"):
        pred, conf, ok = rules(clf, s)[name]
        z = zero[s]
        report[s] = {"zero_shot_alone": outcome(z.max(1) >= ZERO_SHOT_THRESHOLD, z.argmax(1), data[s][1]),
                     "second_opinion": outcome(ok & (conf >= t), pred, data[s][1])}
        print(s, json.dumps(report[s]))
    with open(os.path.join(ROOT, "reports", "rooms_probe.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    if args.save:
        np.savez(args.save, w=clf.coef_.astype(np.float32), b=clf.intercept_.astype(np.float32), threshold=t)


if __name__ == "__main__":
    main()
