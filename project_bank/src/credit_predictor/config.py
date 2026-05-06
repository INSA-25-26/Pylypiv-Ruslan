from pathlib import Path
import credit_predictor
from credit_predictor.version import __version__


PACKAGE_ROOT = Path(credit_predictor.__file__).resolve().parent

PIPELINE_VERSION = __version__
TRAINED_MODEL_DIR = PACKAGE_ROOT / 'models'