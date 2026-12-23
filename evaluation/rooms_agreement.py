"""ML5: does requiring the trained ResNet-50 to agree improve the Rooms label set?

    venv\\Scripts\\python.exe evaluation/rooms_agreement.py --emb D:/EHCV-spike/out

Compares review rules on the 1,340 MIT test images. Nothing is tuned here: the
zero-shot threshold comes from evaluation/calibrate_zero_shot.py and the ResNet
threshold from models/calibration_config.json. The ResNet runs one centre crop, as
a browser would. The dev split is not used, because the ResNet was trained on it.
Writes reports/rooms_agreement.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from calibration.temperature_scaling import TemperatureScaler  # noqa: E402
from inference.tta import TTA_TRANSFORMS  # noqa: E402
from models.cnn_baseline import CNNBaseline  # noqa: E402
from serving.scope import HOME_CLASS_LABELS  # noqa: E402
from utils.checkpoint import load_checkpoint  # noqa: E402

MODELS = os.path.join(ROOT, "models")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(min(1, c + h), 3)]


def resnet_probs(cache, classes):
    if os.path.exists(cache):
        return np.load(cache)
    path = os.path.join(MODELS, "phase2_ema.pth")
    meta = torch.load(path, map_location="cpu", weights_only=True)
    model = CNNBaseline(len(classes), backbone=meta["backbone"], pretrained=False)
    load_checkpoint(path, model, device=torch.device("cpu"))
    model.eval()
    scaler = TemperatureScaler.load(os.path.join(MODELS, "temperature_cnn.json"))
    centre = TTA_TRANSFORMS[0]
    folder = os.path.join(ROOT, "data", "MIT_Indoor", "test")
    files = [os.path.join(folder, c, f) for c in classes for f in sorted(os.listdir(os.path.join(folder, c)))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    out = []
    with torch.inference_mode():
        for i in range(0, len(files), 16):
            x = torch.stack([centre(Image.open(f).convert("RGB")) for f in files[i:i + 16]])
            out.append(scaler.calibrate_probs(model(x)).numpy())
            if i % 320 == 0:
                print(i, flush=True)
    probs = np.concatenate(out)
    np.save(cache, probs)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    args = ap.parse_args()
    torch.set_num_threads(3)
    classes = json.load(open(os.path.join(MODELS, "classes.json")))
    cal = json.load(open(os.path.join(ROOT, "reports", "zero_shot_calibration.json")))
    served = json.load(open(os.path.join(MODELS, "calibration_config.json")))
    d = np.load(os.path.join(args.emb, "img_siglip_quant_test.npz"))
    y = d["labels"]
    labels = np.fromfile(os.path.join(ROOT, "site", "data", "presets.bin"), np.float32).reshape(-1, 768)[:67]
    z = d["emb"] @ labels.T * cal["scale"]
    zp = np.exp(z - z.max(1, keepdims=True))
    zp /= zp.sum(1, keepdims=True)
    rp = resnet_probs(os.path.join(args.emb, "resnet_test_centre.npy"), classes)
    assert rp.shape == zp.shape == (1340, 67)
    zero, res = zp.argmax(1), rp.argmax(1)
    sure = zp.max(1) >= cal["threshold"]
    threshold = served["rejection_threshold"]
    print("served config:", served)
    agree = zero == res
    home = np.isin(np.array(classes), list(HOME_CLASS_LABELS))
    rules = {"zero-shot, confident": (zero, sure), "zero-shot, both agree": (zero, agree),
             "zero-shot, confident and both agree": (zero, sure & agree),
             "zero-shot, confident or both agree": (zero, sure | agree),
             "ResNet, served threshold": (res, rp.max(1) >= threshold),
             "ResNet, served threshold and both agree": (res, (rp.max(1) >= threshold) & agree)}
    report = {"images": 1340, "zero_shot_top1": round(float((zero == y).mean()), 4), "resnet_top1": round(float((res == y).mean()), 4),
              "agree": int(agree.sum()), "right_when_agree": round(float((zero == y)[agree].mean()), 4), "rules": {}}
    for scope, mask in (("all 67 rooms", np.ones(67, bool)), ("24 home rooms", home)):
        for name, (pred, keep) in rules.items():
            s = keep & mask[pred]
            right = int((pred == y)[s].sum())
            total = int(mask[y].sum())
            report["rules"][f"{scope}: {name}"] = {"sorted": int(s.sum()), "right": right, "wrong": int(s.sum()) - right,
                "precision": round(right / int(s.sum()), 4), "ci95": wilson(right, int(s.sum())), "recall": round(right / total, 4)}
    json.dump(report, open(os.path.join(ROOT, "reports", "rooms_agreement.json"), "w"), indent=2)
    print({k: v for k, v in report.items() if k != "rules"})
    for k, v in report["rules"].items():
        print(f"{k:62s} {v}")


if __name__ == "__main__":
    main()
