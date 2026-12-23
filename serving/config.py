"""Environment configuration for serving. Invalid values fail loudly."""
import os

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}


def env_flag(name: str, environ=os.environ) -> bool:
    raw = environ.get(name, "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean (use 1/0, true/false, yes/no, on/off)")


def env_int(name: str, default: int, environ=os.environ) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None


def env_opt_float(name: str, environ=os.environ):
    """None when unset/blank, else the float; a non-number fails loudly."""
    raw = environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None


def cors_origins(environ=os.environ):
    """Which other sites may read the API. None by default: the bundled page is
    same-origin and needs no CORS (BK3). '*' must be asked for by name."""
    raw = environ.get("CORS_ORIGINS", "").strip()
    if raw == "*":
        return "*"
    return [o.strip() for o in raw.split(",") if o.strip()]


def trusted_proxies(environ=os.environ) -> int:
    """How many reverse proxies in front of the app set X-Forwarded-For (BK4).
    0 ignores the header. Too high a number lets a client pick its own address
    and dodge the rate limit, so it is never guessed."""
    n = env_int("TRUSTED_PROXIES", 0, environ)
    if not 0 <= n <= 10:
        raise ValueError(f"TRUSTED_PROXIES={n} must be between 0 and 10")
    return n


def predict_rate_limit(environ=os.environ):
    """flask-limiter limit string for the inference endpoints (/predict,
    /predict_batch). These do real model forward passes -- unlike /health,
    /classes and /, which stay unlimited so the Docker HEALTHCHECK and the
    frontend shell can never be starved by this."""
    raw = environ.get("PREDICT_RATE_LIMIT", "").strip()
    return raw or "30 per minute"
