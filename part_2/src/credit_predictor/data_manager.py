import joblib
from pathlib import Path

PIPELINE_PATH = Path(__file__).parent / "model" / "credit_pipeline.joblib"


def save_pipeline(pipeline, path=None):
    """Save trained pipeline to file."""
    save_path = Path(path) if path else PIPELINE_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path)
    print(f"Pipeline saved to {save_path}")


def load_pipeline(path=None):
    """Load trained pipeline from file."""
    load_path = Path(path) if path else PIPELINE_PATH
    pipeline = joblib.load(load_path)
    print(f"Pipeline loaded from {load_path}")
    return pipeline