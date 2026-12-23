"""HTTP-level contract tests for the Flask API (T2, Phase C).

Imports app.py directly, which loads the real model at import time (a module-
level `Predictor()`) -- paid once per test session via the session-
scoped `client` fixture, not once per test.
"""
import io

import numpy as np
import pytest
from PIL import Image

from serving.scope import HOME_CLASS_LABELS
from serving.web import MAX_BATCH_IMAGES, create_app, limiter


@pytest.fixture(scope="session")
def app_module():
    import app as app_module
    return app_module


@pytest.fixture(scope="session")
def client(app_module):
    app_module.app.testing = True
    with app_module.app.test_client() as c:
        yield c


def _image_bytes(fmt="JPEG", size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format=fmt)
    return buf.getvalue()


# ── /predict: oversize, wrong format, empty ─────────────────────

def test_predict_no_file_is_400(client):
    resp = client.post("/predict", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_predict_empty_file_is_400(client):
    data = {"image": (io.BytesIO(b""), "x.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_predict_wrong_format_is_400(client):
    data = {"image": (io.BytesIO(_image_bytes("GIF")), "x.gif")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_predict_oversize_file_is_413(client, app_module):
    from serving.uploads import MAX_UPLOAD_BYTES
    oversize = b"\0" * (MAX_UPLOAD_BYTES + 1)
    data = {"image": (io.BytesIO(oversize), "big.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 413


def test_predict_valid_image_returns_200(client):
    data = {"image": (io.BytesIO(_image_bytes()), "x.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "prediction" in body and "confidence" in body


def test_predict_does_not_echo_original_image(client):
    """B6: /predict must not echo the upload back as base64 -- the client
    already has the bytes it sent."""
    data = {"image": (io.BytesIO(_image_bytes()), "x.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert "original_image" not in resp.get_json()


def test_predict_does_not_leak_exception_text(client, app_module, monkeypatch):
    """BK2 / CONSTRAINTS rule 6: when TTA or Grad-CAM fails, /predict still
    answers 200 but must not put the exception text (file paths, library
    internals) in the body. It returns a generic message and an error_id that
    matches the server log."""
    secret = "SECRET-internal-path C:/Users/someone/venv/torch.py"

    def _boom(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr("inference.tta.tta_predict", _boom)
    monkeypatch.setattr("serving.predictor.run_gradcam", _boom)
    data = {"image": (io.BytesIO(_image_bytes()), "x.jpg")}
    resp = client.post("/predict?tta=1", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert secret not in resp.get_data(as_text=True)
    body = resp.get_json()
    assert body["tta_used"] is False and "prediction" in body
    for key in ("tta_error", "gradcam_error"):
        assert "error_id=" in body[key], body[key]


# ── /predict_batch: 51 files, per-file error isolation ──────────

def test_predict_batch_too_many_files_is_400(client, app_module):
    files = {"images": [(io.BytesIO(_image_bytes()), f"{i}.jpg")
                         for i in range(MAX_BATCH_IMAGES + 1)]}
    resp = client.post("/predict_batch", data=files, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_predict_batch_exactly_max_files_is_accepted(client, app_module):
    files = {"images": [(io.BytesIO(_image_bytes()), f"{i}.jpg")
                         for i in range(MAX_BATCH_IMAGES)]}
    resp = client.post("/predict_batch", data=files, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert len(resp.get_json()["results"]) == MAX_BATCH_IMAGES


def test_predict_batch_isolates_per_file_errors(client):
    files = {"images": [
        (io.BytesIO(_image_bytes()), "good.jpg"),
        (io.BytesIO(b""), "empty.jpg"),
    ]}
    resp = client.post("/predict_batch", data=files, content_type="multipart/form-data")
    assert resp.status_code == 200
    results = {r["filename"]: r for r in resp.get_json()["results"]}
    assert "error" not in results["good.jpg"]
    assert results["empty.jpg"]["review_reason"] == "invalid"


# ── threshold boundary (mocked, deterministic) ──────────────────

def _mock_batch_predict_factory(app_module, target_class, target_prob):
    idx = app_module.predictor.classes.index(target_class)

    def _fake(model, pil_images, device, scaler=None):
        import torch
        probs = np.full((len(pil_images), len(app_module.predictor.classes)), 1e-6, dtype=np.float32)
        probs[:, idx] = target_prob
        return torch.from_numpy(probs)
    return _fake


@pytest.mark.parametrize("epsilon,expect_in_scope", [(1e-4, True), (-1e-4, False)])
def test_predict_batch_threshold_boundary(client, app_module, monkeypatch, epsilon, expect_in_scope):
    threshold = app_module.predictor.threshold
    fake = _mock_batch_predict_factory(app_module, "kitchen", threshold + epsilon)
    monkeypatch.setattr("inference.tta.single_predict_batch", fake)

    files = {"images": [(io.BytesIO(_image_bytes()), "probe.jpg")]}
    resp = client.post("/predict_batch", data=files,
                        content_type="multipart/form-data", query_string={"tta": "0"})
    assert resp.status_code == 200
    row = resp.get_json()["results"][0]
    assert row["in_scope"] is expect_in_scope
    assert row["review_reason"] == (None if expect_in_scope else "low_confidence")


# ── B7: security headers + rate limiting wiring ─────────────────

def test_security_headers_present(client):
    resp = client.get("/health")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    csp = resp.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp
    # frontend/index.html's <script>/<style> are inline with no build step;
    # a bare default-src 'self' silently breaks the whole page (verified
    # live in a browser) -- these must stay whitelisted.
    assert "script-src 'self' 'unsafe-inline'" in csp
    assert "style-src 'self' 'unsafe-inline'" in csp
    # blob: object URLs back every uploaded-photo thumbnail; 'self' alone
    # does not cover the blob: scheme.
    assert "img-src 'self' blob:" in csp


def test_predict_is_rate_limited(client):
    """Confirms the limiter is actually wired to /predict (not just imported):
    flask-limiter's per-request headers appear only on a limited route."""
    data = {"image": (io.BytesIO(_image_bytes()), "x.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert "X-RateLimit-Limit" in resp.headers


def test_health_is_not_rate_limited(client):
    """/health backs the Docker HEALTHCHECK -- it must never be throttled."""
    resp = client.get("/health")
    assert "X-RateLimit-Limit" not in resp.headers


# ── B8: /metrics ─────────────────────────────────────────────────

def test_metrics_reflects_recent_predict_calls(client):
    data = {"image": (io.BytesIO(_image_bytes()), "x.jpg")}
    client.post("/predict", data=data, content_type="multipart/form-data")

    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["predict"]["requests"] >= 1
    assert body["predict"]["p50_ms"] is not None
    assert body["tagged"] + body["reviewed"] >= 1
    assert 0.0 <= body["review_rate"] <= 1.0


def test_metrics_is_not_rate_limited(client):
    resp = client.get("/metrics")
    assert "X-RateLimit-Limit" not in resp.headers


# ── F2: /classes exposes the home-label map for the correction UI ──

def test_classes_includes_home_labels(client, app_module):
    resp = client.get("/classes")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["home_labels"] == HOME_CLASS_LABELS
    assert set(body["home_labels"]).issubset(set(body["classes"]))


# ── M2: optional margin rule through the real endpoint ──────────

def _near_tie_predict(app_module):
    top, second = app_module.predictor.classes.index("kitchen"), app_module.predictor.classes.index("bedroom")

    def _fake(model, pil_images, device, scaler=None):
        import torch
        probs = np.full((len(pil_images), len(app_module.predictor.classes)), 1e-6, dtype=np.float32)
        probs[:, top], probs[:, second] = 0.55, 0.44    # confident enough, margin 0.11
        return torch.from_numpy(probs)
    return _fake


def _post_probe(client):
    files = {"images": [(io.BytesIO(_image_bytes()), "tie.jpg")]}
    resp = client.post("/predict_batch", data=files,
                       content_type="multipart/form-data", query_string={"tta": "0"})
    assert resp.status_code == 200
    return resp.get_json()["results"][0]


def test_margin_rule_is_off_by_default(client, app_module, monkeypatch):
    monkeypatch.delenv("REVIEW_MARGIN_MIN", raising=False)
    monkeypatch.setattr("inference.tta.single_predict_batch", _near_tie_predict(app_module))
    row = _post_probe(client)
    assert row["in_scope"] is True and row["review_reason"] is None


def test_margin_rule_routes_a_near_tie_when_enabled(client, app_module, monkeypatch):
    monkeypatch.setenv("REVIEW_MARGIN_MIN", "0.3")
    monkeypatch.setattr("inference.tta.single_predict_batch", _near_tie_predict(app_module))
    row = _post_probe(client)
    assert row["in_scope"] is False and row["review_reason"] == "low_margin"


def test_malformed_review_setting_fails_loudly(app_module, monkeypatch):
    monkeypatch.setenv("REVIEW_ENTROPY_MAX", "abc")
    with pytest.raises(ValueError):
        app_module.predictor.policy()


def test_confident_non_home_prediction_is_out_of_scope(client, app_module, monkeypatch):
    fake = _mock_batch_predict_factory(app_module, "casino", 0.95)   # casino is not a home class
    monkeypatch.setattr("inference.tta.single_predict_batch", fake)
    row = _post_probe(client)
    assert row["in_scope"] is False and row["review_reason"] == "out_of_scope"


# ── M10: one batched forward pass, results in upload order ──────

def test_batch_runs_a_single_forward_pass_and_keeps_upload_order(client, app_module, monkeypatch):
    calls = []
    order = [app_module.predictor.classes.index(c) for c in ("kitchen", "casino", "bedroom")]

    def _fake(model, pil_images, device, scaler=None):
        import torch
        calls.append(len(pil_images))
        probs = np.full((len(pil_images), len(app_module.predictor.classes)), 1e-6, dtype=np.float32)
        for i in range(len(pil_images)):
            probs[i, order[i]] = 0.9                      # distinct class per position
        return torch.from_numpy(probs)

    monkeypatch.setattr("inference.tta.single_predict_batch", _fake)
    files = {"images": [(io.BytesIO(_image_bytes()), "a.jpg"), (io.BytesIO(b""), "bad.jpg"),
                        (io.BytesIO(_image_bytes()), "b.jpg"), (io.BytesIO(_image_bytes()), "c.jpg")]}
    resp = client.post("/predict_batch", data=files, content_type="multipart/form-data",
                       query_string={"tta": "0"})
    rows = resp.get_json()["results"]
    assert calls == [3]                                    # 3 valid images, ONE call
    assert [r["filename"] for r in rows] == ["a.jpg", "bad.jpg", "b.jpg", "c.jpg"]
    assert rows[1]["review_reason"] == "invalid"
    assert [r.get("prediction") for r in rows] == ["kitchen", None, "casino", "bedroom"]
    assert resp.get_json()["summary"] == {"n": 4, "tagged": 2, "review": 2}   # kitchen + bedroom


def test_batch_of_only_invalid_files_never_touches_the_model(client, app_module, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("model must not run when every file is invalid")

    monkeypatch.setattr("inference.tta.single_predict_batch", _boom)
    files = {"images": [(io.BytesIO(b""), "x.jpg"), (io.BytesIO(b"notanimage"), "y.jpg")]}
    resp = client.post("/predict_batch", data=files, content_type="multipart/form-data",
                       query_string={"tta": "0"})
    assert resp.status_code == 200
    assert resp.get_json()["summary"] == {"n": 2, "tagged": 0, "review": 2}


def test_batch_uses_one_view_by_default_and_tta_when_asked(client, app_module, monkeypatch):
    used = []

    def _recorder(tag):
        def _fake(model, pil_images, device, scaler=None):
            import torch
            used.append(tag)
            return torch.full((len(pil_images), len(app_module.predictor.classes)), 1.0 / len(app_module.predictor.classes))
        return _fake

    monkeypatch.setattr("inference.tta.tta_predict_batch", _recorder("tta"))
    monkeypatch.setattr("inference.tta.single_predict_batch", _recorder("single"))
    for query, expected in (({}, "single"), ({"tta": "0"}, "single"), ({"tta": "1"}, "tta")):
        files = {"images": [(io.BytesIO(_image_bytes()), "p.jpg")]}
        body = client.post("/predict_batch", data=files, content_type="multipart/form-data",
                           query_string=query).get_json()
        assert used[-1] == expected and body["tta_used"] is (expected == "tta")


# ── Phase 8: one error shape, same origin, one routing rule ───────

def test_every_error_is_json(client):
    for resp, code in ((client.get("/nope"), 404), (client.get("/predict"), 405)):
        assert resp.status_code == code
        assert resp.is_json and resp.get_json()["error"]
    assert "POST" in client.get("/predict").headers["Allow"]


def test_rate_limit_answer_is_json_with_a_wait_time(client, app_module):
    limiter.reset()
    try:
        codes = [client.post("/predict").status_code for _ in range(30)]
        assert set(codes) == {400}                 # no file sent, so the model never runs
        resp = client.post("/predict")
        assert resp.status_code == 429
        body = resp.get_json()
        # 61: the limits library rounds the end of the one-minute window up a second.
        assert 1 <= body["retry_after"] <= 61 and str(body["retry_after"]) in body["error"]
    finally:
        limiter.reset()                 # leave the other tests their quota


def test_other_sites_get_no_cors_headers_by_default(client):
    resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in resp.headers


@pytest.mark.parametrize("cls,conf,reason", [("kitchen", 0.9, None), ("casino", 0.9, "out_of_scope"),
                                             ("kitchen", 0.2, "low_confidence")])
def test_both_endpoints_give_the_same_answer(client, app_module, monkeypatch, cls, conf, reason):
    import torch
    n = len(app_module.predictor.classes)
    probs = torch.full((n,), (1 - conf) / (n - 1))
    probs[app_module.predictor.classes.index(cls)] = conf
    monkeypatch.setattr("inference.tta.single_predict", lambda *a, **k: probs)
    monkeypatch.setattr("inference.tta.single_predict_batch", lambda m, ims, *a, **k: probs.repeat(len(ims), 1))
    one = client.post("/predict?tta=0", data={"image": (io.BytesIO(_image_bytes()), "x.jpg")},
                      content_type="multipart/form-data").get_json()
    row = client.post("/predict_batch?tta=0", data={"images": (io.BytesIO(_image_bytes()), "x.jpg")},
                      content_type="multipart/form-data").get_json()["results"][0]
    row.pop("filename")
    assert {k: one[k] for k in row} == row
    assert one["prediction"] == cls and one["review_reason"] == reason
    assert "classes" not in one


# ── BK7: the application factory ────────────────────────────────

@pytest.mark.parametrize("name,value", [("REVIEW_MARGIN_MIN", "abc"), ("TRUSTED_PROXIES", "many")])
def test_a_malformed_setting_stops_startup(app_module, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        create_app(app_module.predictor)


def test_without_a_model_the_server_answers_503(app_module):
    import copy
    empty = copy.copy(app_module.predictor)
    empty.model = None
    with create_app(empty).test_client() as c:
        assert c.get("/health").get_json()["baseline_loaded"] is False
        for path, field in (("/predict", "image"), ("/predict_batch", "images")):
            resp = c.post(path, data={field: (io.BytesIO(_image_bytes()), "x.jpg")},
                          content_type="multipart/form-data")
            assert resp.status_code == 503 and "error" in resp.get_json()
