"""The served model and everything that belongs to it: classes, calibration, threshold,
the lock around model execution, and the rule that turns probabilities into an answer.

Only the CNN is served. The HOG-SVM arm is retired and the fusion arm lost to the CNN
on the test set (82.01% against 83.21%); see docs/RESEARCH.md.
"""
import base64
import io
import json
import os
import threading

import matplotlib

matplotlib.use("Agg")  # pytorch_grad_cam imports pyplot; a server has no display

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from serving.artifacts import ArtifactError, ensure_weights, load_classes, load_manifest
from serving.config import env_opt_float
from serving.routing import RoutingPolicy, review_reason
from serving.scope import HOME_CLASS_LABELS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT, "models")
DEFAULT_THRESHOLD = 0.30  # only when models/calibration_config.json is missing


def pretty_label(cls: str) -> str:
    """Display label for a raw class: curated home label if present, else a
    title-cased fallback so out-of-scope predictions still read cleanly."""
    return HOME_CLASS_LABELS.get(cls, cls.replace("_", " ").title())


def run_gradcam(model, input_tensor, target_layer, pred_idx, image_float):
    cam = GradCAM(model=model, target_layers=[target_layer])
    grey = cam(input_tensor=input_tensor.clone().detach(), targets=[ClassifierOutputTarget(pred_idx)])[0]
    buf = io.BytesIO()
    Image.fromarray(show_cam_on_image(image_float, grey, use_rgb=True).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class Predictor:
    """One model shared by every server thread.

    Grad-CAM registers hooks on the model and concurrent forward passes would
    interleave them, so all model execution holds `_lock`. Upload parsing and
    validation still run concurrently.

    `strict` (STRICT_STARTUP=1, set in the container) turns a missing or
    unverifiable artifact into a startup failure instead of a server that only
    returns 503s.
    """

    def __init__(self, strict: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")
        self._lock = threading.Lock()
        self.classes, self.model, self._cam_layer = [], None, None
        try:
            self.classes = load_classes(os.path.join(MODELS_DIR, "classes.json"))
            self.model, self._cam_layer = self._load_model()
        except Exception as e:
            if strict:
                raise
            print(f"[WARN] Could not load the model: {e}")
        self.scaler = self._load_scaler()
        self.threshold = self._load_threshold()

    def _load_model(self):
        """The EMA-only export described in models/serving_manifest.json. It is
        downloaded and sha256-verified on first start when absent, so a fresh clone
        or container needs no hand-placed files. MODEL_PATH moves the file and
        MODEL_URL changes the source; the checksum is enforced either way."""
        from models.cnn_baseline import CNNBaseline
        from utils.checkpoint import load_checkpoint

        manifest = load_manifest(os.path.join(MODELS_DIR, "serving_manifest.json"))
        path = os.environ.get("MODEL_PATH") or os.path.join(MODELS_DIR, manifest["filename"])
        ensure_weights(path, os.environ.get("MODEL_URL") or manifest["url"], manifest["sha256"], manifest["size"])
        meta = torch.load(path, map_location="cpu", weights_only=True)
        if int(meta["num_classes"]) != len(self.classes):
            raise ArtifactError(f"{path} has {meta['num_classes']} outputs but "
                                f"classes.json lists {len(self.classes)} classes")
        model = CNNBaseline(len(self.classes), backbone=meta["backbone"], pretrained=False)
        load_checkpoint(path, model, device=self.device)
        model.to(self.device).eval()
        print(f"[INFO] Serving {meta['backbone']} EMA from {path} (val_acc={meta['val_acc']:.2f}%)")
        return model, model.model.layer4[-1]

    @staticmethod
    def _load_scaler():
        path = os.path.join(MODELS_DIR, "temperature_cnn.json")
        if not os.path.exists(path):
            print("[INFO] No temperature scaler found. Confidence scores are uncalibrated.\n"
                  "       Run: python calibration/run_calibration.py")
            return None
        from calibration.temperature_scaling import TemperatureScaler
        scaler = TemperatureScaler.load(path)
        print(f"[LOADED] Temperature scaler  T={scaler.T:.4f}")
        return scaler

    @staticmethod
    def _load_threshold() -> float:
        """Fitted on calibrated confidence by calibration/run_calibration.py."""
        path = os.path.join(MODELS_DIR, "calibration_config.json")
        if not os.path.exists(path):
            print(f"[INFO] No calibration_config.json; using default threshold {DEFAULT_THRESHOLD}")
            return DEFAULT_THRESHOLD
        with open(path, encoding="utf-8") as f:
            threshold = float(json.load(f).get("rejection_threshold", DEFAULT_THRESHOLD))
        print(f"[LOADED] Calibrated rejection threshold = {threshold:.4f}")
        return threshold

    def policy(self) -> RoutingPolicy:
        """Built per call from the live threshold. REVIEW_MARGIN_MIN and
        REVIEW_ENTROPY_MAX switch on the optional M2 rules (off by default)."""
        return RoutingPolicy(conf_min=self.threshold,
                             margin_min=env_opt_float("REVIEW_MARGIN_MIN"),
                             entropy_max=env_opt_float("REVIEW_ENTROPY_MAX"))

    def classify(self, probs, policy: RoutingPolicy) -> dict:
        """One photo's answer. Both endpoints use it, so they cannot disagree (BK5)."""
        idx = int(np.argmax(probs))
        cls = self.classes[idx]
        reason = review_reason(probs, cls in HOME_CLASS_LABELS, policy)
        return {
            "prediction":    cls,
            "label":         pretty_label(cls),
            "confidence":    float(probs[idx]),
            "in_scope":      reason is None,
            "review":        reason is not None,
            "review_reason": reason,
            "top5": [{"class": self.classes[i], "label": pretty_label(self.classes[i]), "prob": float(probs[i])}
                     for i in np.argsort(probs)[::-1][:5]],
        }

    # Averaging several views (tta) is opt-in: +0.67 points on 1,340 test photos is inside
    # the noise, and it takes about four times as long (ML6, DECISIONS D26).
    def probabilities(self, image, tta: bool = False):
        from inference import tta as views
        run = views.tta_predict if tta else views.single_predict
        with self._lock:
            return run(self.model, image, self.device, scaler=self.scaler).numpy()

    def probabilities_batch(self, images, tta: bool = False):
        """One batched forward pass over every image (M10)."""
        from inference import tta as views
        run = views.tta_predict_batch if tta else views.single_predict_batch
        with self._lock:
            return run(self.model, images, self.device, scaler=self.scaler).numpy()

    def explain(self, image, class_index: int) -> str:
        """Base64 PNG of the Grad-CAM heat map for one class."""
        from data.dataset_loader import get_transforms
        pixels = np.array(image.resize((224, 224), Image.LANCZOS)).astype(np.float32) / 255.0
        tensor = get_transforms(train=False)(image.resize((224, 224))).unsqueeze(0).float().to(self.device)
        with self._lock:
            return run_gradcam(self.model, tensor, self._cam_layer, class_index, pixels)
