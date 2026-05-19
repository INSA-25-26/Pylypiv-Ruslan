import joblib
from pathlib import Path

from credit_predictor.config import get_logger

PIPELINE_PATH = Path(__file__).parent / "models" / "credit_pipeline.joblib"

log = get_logger()


def save_pipeline(pipeline, path=None):
    """Save trained pipeline to file."""
    save_path = Path(path) if path else PIPELINE_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path)
    log.info("Pipeline saved", extra={"event": "pipeline_saved", "path": str(save_path)})


def load_pipeline(path=None):
    """Load trained pipeline from file."""
    load_path = Path(path) if path else PIPELINE_PATH
    pipeline = joblib.load(load_path)
    log.info("Pipeline loaded", extra={"event": "pipeline_loaded", "path": str(load_path)})
    return pipeline
