"""The Flask application: create_app(predictor) wires limits, headers, errors and routes."""
import json
import logging
import math
import os
import time
import uuid

import numpy as np
from flask import Blueprint, Flask, current_app, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from serving.config import cors_origins, predict_rate_limit, trusted_proxies
from serving.metrics import Metrics
from serving.predictor import ROOT
from serving.scope import HOME_CLASS_LABELS
from serving.uploads import MAX_REQUEST_BYTES, UploadError, load_validated_image

MAX_BATCH_IMAGES = 50
SERVED_MODELS = {"baseline"}

# Structured request log (one JSON object per line), separate from the human-readable
# application log so log tools can parse it (B8).
access_logger = logging.getLogger("access")

# In-memory storage: fine for the single waitress process this serves today (B4).
# Several processes would each keep their own count.
limiter = Limiter(get_remote_address, headers_enabled=True, storage_uri="memory://")

pages = Blueprint("pages", __name__)
status = Blueprint("status", __name__)
predictions = Blueprint("predictions", __name__)


def create_app(predictor) -> Flask:
    """Settings are read here, so a malformed one stops startup, not the first request."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.config["PREDICT_RATE_LIMIT"] = predict_rate_limit()
    app.extensions["predictor"] = predictor
    app.extensions["metrics"] = Metrics()  # one process only, see serving/metrics.py
    predictor.policy()

    # No CORS headers unless CORS_ORIGINS names a site: the bundled page is same-origin (BK3).
    origins = cors_origins()
    if origins:
        CORS(app, origins=origins)
    # Behind a proxy every visitor shares its socket address, and so one rate limit bucket.
    # Read the visitor's address from the headers only for a declared number of proxies (BK4).
    hops = trusted_proxies()
    if hops:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops)

    limiter.init_app(app)
    app.after_request(security_headers)
    app.register_error_handler(413, too_large)
    app.register_error_handler(HTTPException, http_error)
    for blueprint in (pages, status, predictions):
        app.register_blueprint(blueprint)
    return app


def _predictor():
    return current_app.extensions["predictor"]


def _metrics() -> Metrics:
    return current_app.extensions["metrics"]


def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # frontend/index.html is one file with no build step, so its script and style are
    # inline ('unsafe-inline'), and it shows thumbnails from blob: URLs, which 'self'
    # does not cover. Nothing external is allowed, which is what this header buys.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' blob:"
    )
    return response


def too_large(_err):
    """Flask aborts oversized bodies before the view runs; keep that JSON."""
    return jsonify({"error": f"Request exceeds the {MAX_REQUEST_BYTES // (1024 * 1024)} MB "
                             f"limit; send fewer photos per request."}), 413


def http_error(err):
    """Every error is JSON (BK1): Flask's own 404, 405 and 429 pages are HTML."""
    if err.code is None or err.code < 400:
        return err                                 # a redirect is not an error
    response = err.get_response()                  # keeps headers such as Allow
    body = {"error": err.description or err.name}
    if err.code == 429:
        limit = limiter.current_limit
        wait = max(1, math.ceil(limit.reset_at - time.time())) if limit else 60
        body = {"error": f"Too many requests. Try again in {wait} seconds.", "retry_after": wait}
    response.data = json.dumps(body)
    response.content_type = "application/json"
    return response


def log_failure(what: str) -> str:
    """Log the traceback under an id and return only the id: exception text can carry
    file paths and library internals (CONSTRAINTS #6). Call from an except block."""
    error_id = uuid.uuid4().hex[:12]
    current_app.logger.exception("%s failed (error_id=%s)", what, error_id)
    return error_id


def log_request(endpoint: str, **fields):
    access_logger.info(json.dumps({"endpoint": endpoint, **fields}))


@pages.get("/")
def index():
    """The interior tagger page, same origin as the API."""
    return send_from_directory(os.path.join(ROOT, "frontend"), "index.html")


@status.get("/health")
def health():
    p = _predictor()
    return jsonify({"status": "ok", "device": str(p.device), "baseline_loaded": p.model is not None,
                    "num_classes": len(p.classes), "classes": p.classes})


@status.get("/classes")
def get_classes():
    # home_labels is the single source of truth for the page's correction list (F2);
    # never copy HOME_CLASS_LABELS to the client, or the two will drift.
    return jsonify({"classes": _predictor().classes, "home_labels": HOME_CLASS_LABELS})


@status.get("/metrics")
def get_metrics():
    """p50/p95 latency per endpoint and the tagged-vs-review split (B8)."""
    return jsonify(_metrics().snapshot())


@predictions.post("/predict")
@limiter.limit(lambda: current_app.config["PREDICT_RATE_LIMIT"])
def predict():
    """One photo with a Grad-CAM explanation."""
    t0 = time.monotonic()
    p = _predictor()
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    model_type = request.form.get("model", "baseline")
    if model_type not in SERVED_MODELS:
        return jsonify({"error": f"Unknown model '{model_type}'. Served models: {sorted(SERVED_MODELS)}. "
                                 f"Fusion is a disabled research arm (see docs/RESEARCH.md)."}), 400
    if p.model is None:
        return jsonify({"error": "Model not loaded; see the server log."}), 503
    try:
        image = load_validated_image(request.files["image"]).convert("RGB")
    except UploadError as e:
        return jsonify({"error": e.message}), e.status

    try:
        result = {"model": model_type, "tta_used": request.values.get("tta", "0") == "1"}
        try:
            probs = p.probabilities(image, tta=result["tta_used"])
        except Exception:
            if not result["tta_used"]:
                raise
            result["tta_used"] = False
            result["tta_error"] = f"TTA failed, used a single view instead (error_id={log_failure('TTA in /predict')})"
            probs = p.probabilities(image, tta=False)
        result["calibrated"] = p.scaler is not None
        result["temperature"] = p.scaler.T if p.scaler else 1.0
        result.update(p.classify(probs, p.policy()))
        try:
            result["gradcam"] = p.explain(image, int(np.argmax(probs)))
        except Exception:
            result["gradcam_error"] = f"Grad-CAM failed (error_id={log_failure('Grad-CAM in /predict')})"

        latency_ms = (time.monotonic() - t0) * 1000
        _metrics().record_latency("predict", latency_ms)
        _metrics().record_outcome(in_scope=result["in_scope"])
        log_request("predict", latency_ms=round(latency_ms, 1), prediction=result["prediction"],
                    confidence=result["confidence"], review_reason=result["review_reason"])
        return jsonify(result)
    except Exception:
        return jsonify({"error": "Internal error while processing the image.",
                        "error_id": log_failure("/predict")}), 500


@predictions.post("/predict_batch")
@limiter.limit(lambda: current_app.config["PREDICT_RATE_LIMIT"])
def predict_batch():
    """Many photos (repeated form field 'images'): a room tag and a review flag each.
    No Grad-CAM here; /predict gives it for one photo. A bad file is reported in its
    own row and never aborts the batch."""
    t0 = time.monotonic()
    p = _predictor()
    if p.model is None:
        return jsonify({"error": "Model not loaded; see the server log."}), 503
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images provided (form field 'images')."}), 400
    if len(files) > MAX_BATCH_IMAGES:
        return jsonify({"error": f"Too many images ({len(files)}); max {MAX_BATCH_IMAGES} per batch."}), 400
    use_tta = request.values.get("tta", "0") == "1"

    try:
        results, valid = [None] * len(files), []     # valid: (slot, filename, RGB image)
        for slot, fs in enumerate(files):
            name = fs.filename or "(unnamed)"
            try:
                valid.append((slot, name, load_validated_image(fs).convert("RGB")))
            except UploadError as e:
                results[slot] = {"filename": name, "error": e.message, "review": True, "review_reason": "invalid"}
        if valid:
            policy = p.policy()
            all_probs = p.probabilities_batch([image for _, _, image in valid], tta=use_tta)
            for (slot, name, _), probs in zip(valid, all_probs):
                results[slot] = {"filename": name, **p.classify(probs, policy)}

        review = sum(row["review"] for row in results)
        for row in results:
            _metrics().record_outcome(in_scope=not row["review"])
        latency_ms = (time.monotonic() - t0) * 1000
        _metrics().record_latency("predict_batch", latency_ms)
        log_request("predict_batch", latency_ms=round(latency_ms, 1), n=len(files),
                    tagged=len(files) - review, review=review)
        return jsonify({"results": results,
                        "summary": {"n": len(files), "tagged": len(files) - review, "review": review},
                        "threshold": p.threshold, "tta_used": use_tta})
    except Exception:
        return jsonify({"error": "Internal error while processing the batch.",
                        "error_id": log_failure("/predict_batch")}), 500
