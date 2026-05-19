import os
import sys
import json
import logging
from pathlib import Path

import credit_predictor
from credit_predictor.version import __version__


PACKAGE_ROOT = Path(credit_predictor.__file__).resolve().parent
PROJECT_ROOT = Path.cwd().parent
DATA_PATH = PROJECT_ROOT / "part_1" / "data" / "bank-additional-full.csv"

PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", __version__)
TRAINED_MODEL_DIR = Path(os.getenv("TRAINED_MODEL_DIR", PACKAGE_ROOT / "models"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_LEVEL = getattr(logging, LOG_LEVEL, logging.INFO)

# "json" -> structured logs that Loki/LogQL can parse with `| json`
# "text" -> plain human-readable logs (handy for local debugging)
LOG_FORMAT = os.getenv("LOG_FORMAT", "json").lower()


# Standard LogRecord attributes - everything else passed via `extra=`
# is treated as a structured field and emitted into the JSON payload.
_STD_ATTRS = set(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Render each log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # structured fields passed through logging's `extra=`
        for key, value in record.__dict__.items():
            if key not in _STD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _build_handler() -> logging.Handler:
    handler = logging.StreamHandler(sys.stdout)
    if LOG_FORMAT == "text":
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
    else:
        handler.setFormatter(JsonFormatter())
    return handler


# Configure the application logger explicitly (with its own handler) so the
# format survives uvicorn re-configuring the root logger. Logs go to stdout,
# where Promtail collects them and ships them to Loki.
_logger = logging.getLogger("credit_predictor")
if not _logger.handlers:
    _logger.addHandler(_build_handler())
_logger.setLevel(LOG_LEVEL)
_logger.propagate = False


def get_logger():
    return _logger
