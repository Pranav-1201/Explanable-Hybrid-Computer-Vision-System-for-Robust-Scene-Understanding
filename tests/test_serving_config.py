import pytest

from serving.config import cors_origins, env_flag, env_int, env_opt_float, predict_rate_limit, trusted_proxies


@pytest.mark.parametrize("raw,expected", [("1", True), ("true", True), ("ON", True),
                                          ("", False), ("0", False), ("no", False)])
def test_env_flag(raw, expected):
    assert env_flag("X", {"X": raw}) is expected


def test_env_flag_unset_is_false():
    assert env_flag("X", {}) is False


def test_env_flag_rejects_garbage():
    with pytest.raises(ValueError):
        env_flag("X", {"X": "maybe"})


def test_env_int():
    assert env_int("P", 5000, {}) == 5000
    assert env_int("P", 5000, {"P": "7860"}) == 7860
    with pytest.raises(ValueError):
        env_int("P", 5000, {"P": "abc"})


def test_env_opt_float():
    assert env_opt_float("M", {}) is None
    assert env_opt_float("M", {"M": "  "}) is None
    assert env_opt_float("M", {"M": "0.25"}) == 0.25
    with pytest.raises(ValueError):
        env_opt_float("M", {"M": "abc"})


def test_cors_origins():
    assert cors_origins({}) == []            # BK3: same origin only unless asked
    assert cors_origins({"CORS_ORIGINS": ""}) == []
    assert cors_origins({"CORS_ORIGINS": "*"}) == "*"
    assert cors_origins({"CORS_ORIGINS": "https://a.example, https://b.example"}) == [
        "https://a.example", "https://b.example"]


def test_predict_rate_limit_default():
    assert predict_rate_limit({}) == "30 per minute"


def test_predict_rate_limit_override():
    assert predict_rate_limit({"PREDICT_RATE_LIMIT": "5 per second"}) == "5 per second"


def test_trusted_proxies():
    assert trusted_proxies({}) == 0
    assert trusted_proxies({"TRUSTED_PROXIES": "1"}) == 1
    for bad in ("-1", "99", "yes"):
        with pytest.raises(ValueError):
            trusted_proxies({"TRUSTED_PROXIES": bad})


@pytest.mark.parametrize("hops,sent,expected", [
    (0, "203.0.113.9", "127.0.0.1"),               # header ignored when no proxy is declared
    (1, "203.0.113.9", "203.0.113.9"),
    (1, "6.6.6.6, 203.0.113.9", "203.0.113.9"),    # a visitor cannot add a fake address in front
])
def test_visitor_address_through_the_real_server(hops, sent, expected):
    """BK4, end to end: waitress drops X-Forwarded-For unless told otherwise, so a
    test of ProxyFix alone would pass while production kept one shared bucket."""
    import threading
    import urllib.request

    from flask import Flask, request
    from waitress.server import create_server
    from werkzeug.middleware.proxy_fix import ProxyFix

    from serve import proxy_options

    app = Flask(__name__)
    app.add_url_rule("/", view_func=lambda: request.remote_addr)
    if hops:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops)
    server = create_server(app, host="127.0.0.1", port=0, **proxy_options(hops))
    threading.Thread(target=server.run, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{server.effective_port}/", headers={"X-Forwarded-For": sent})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.read().decode() == expected
    finally:
        server.trigger.pull_trigger(server.close)   # close inside its own loop, not under it
