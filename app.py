"""Builds the application that serve.py runs. `python app.py` starts Flask's own server.

The model lives in serving/predictor.py, the routes in serving/web.py.
"""
import logging
import warnings

warnings.filterwarnings("ignore")
# Tracebacks go to the log and never to the client, so the log must have a sink.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")

from serving.config import env_flag  # noqa: E402
from serving.predictor import Predictor  # noqa: E402
from serving.web import create_app  # noqa: E402

predictor = Predictor(strict=env_flag("STRICT_STARTUP"))
app = create_app(predictor)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
