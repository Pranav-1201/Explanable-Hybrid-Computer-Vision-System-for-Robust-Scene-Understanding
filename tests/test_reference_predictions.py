"""The served model must give the same answers after a library upgrade (BK6).

tests/reference_predictions.json holds the 67 probabilities for the public sample
photos, recorded with torch 2.5.1. Re-record only when the model itself changes:

    python tests/test_reference_predictions.py
"""
import json
import os

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "..", "site", "samples")
REFERENCE = os.path.join(HERE, "reference_predictions.json")


def predictions():
    import torch

    import app
    names = sorted(f for f in os.listdir(SAMPLES) if f.endswith((".jpg", ".webp", ".png")))
    images = [Image.open(os.path.join(SAMPLES, f)).convert("RGB") for f in names]
    p = app.predictor
    device, p.device = p.device, torch.device("cpu")   # the recorded values are from the CPU
    p.model.to(p.device)
    try:
        probs = p.probabilities_batch(images, tta=True)   # recorded with averaged views
    finally:
        p.device = device
        p.model.to(device)
    return dict(zip(names, probs))


# The container image leaves site/ out, so there is nothing to compare there; CI's main job has it.
@pytest.mark.skipif(not os.path.isdir(SAMPLES), reason="site/ is not in this image")
def test_same_answers_as_the_recorded_version():
    with open(REFERENCE, encoding="utf-8") as f:
        want = json.load(f)
    got = predictions()
    assert got.keys() == want.keys() and len(want) == 6
    for name, probs in got.items():
        assert np.abs(probs - np.array(want[name])).max() < 1e-3, name


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    with open(REFERENCE, "w", encoding="utf-8", newline="\n") as f:
        json.dump({k: [round(float(p), 6) for p in v] for k, v in predictions().items()}, f, indent=0)
        f.write("\n")
