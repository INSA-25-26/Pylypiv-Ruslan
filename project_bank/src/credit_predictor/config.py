import os
import logging
from pathlib import Path
import credit_predictor
from credit_predictor.version import __version__


PACKAGE_ROOT = Path(credit_predictor.__file__).resolve().parent
PROJECT_BANK_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_BANK_ROOT.parent
DATA_PATH = REPO_ROOT / "part_1" / "data" / "bank-additional-full.csv"

PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", __version__)
TRAINED_MODEL_DIR = Path(os.getenv("TRAINED_MODEL_DIR", PACKAGE_ROOT / "models"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_LEVEL = getattr(logging, LOG_LEVEL, logging.INFO)

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)


def get_logger():
    return logging.getLogger("credit_predictor")
