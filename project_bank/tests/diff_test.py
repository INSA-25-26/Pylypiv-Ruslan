import pytest
import json
import numpy as np
import pandas as pd
from pathlib import Path


from credit_predictor.train_pipeline import build_pipeline
REFERENCE_DIR = Path(__file__).parent / "reference"


def _save_ref(name, data):
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(REFERENCE_DIR / f"{name}.json", "w") as f:
        json.dump(data, f)

def _load_ref(name):
    path = REFERENCE_DIR / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@pytest.fixture
def trained_pipeline():
    np.random.seed(99)
    n = 60
    X = pd.DataFrame({
        "age": np.random.randint(18, 70, n),
        "job": np.random.choice(["admin.", "technician", "services"], n),
        "marital": np.random.choice(["married", "single"], n),
        "education": np.random.choice(["basic.4y", "high.school"], n),
        "default": np.random.choice(["no", "yes"], n),
        "housing": np.random.choice(["yes", "no"], n),
        "loan": np.random.choice(["yes", "no"], n),
        "contact": np.random.choice(["cellular", "telephone"], n),
        "month": np.random.choice(["may", "jun"], n),
        "day_of_week": np.random.choice(["mon", "tue"], n),
        "duration": np.random.randint(0, 1000, n),
        "campaign": np.random.randint(1, 20, n),
        "pdays": np.random.choice([999, 3, 6], n),
        "previous": np.random.randint(0, 5, n),
        "poutcome": np.random.choice(["nonexistent", "failure", "success"], n),
        "emp.var.rate": np.round(np.random.uniform(-3, 2, n), 4),
        "cons.price.idx": np.round(np.random.uniform(92, 95, n), 4),
        "cons.conf.idx": np.round(np.random.uniform(-50, -20, n), 4),
        "euribor3m": np.round(np.random.uniform(0.5, 5, n), 4),
        "nr.employed": np.round(np.random.uniform(4900, 5300, n), 4),
    })
    y = pd.Series(np.random.choice([0, 1], n))
    pipe = build_pipeline()
    pipe.fit(X, y)
    return pipe, X


def test_predictions_match_reference(trained_pipeline):
    pipe, X = trained_pipeline
    preds = pipe.predict(X).tolist()
    ref = _load_ref("predictions")

    if ref is None:
        _save_ref("predictions", {"predictions": preds})
        pytest.skip("Reference created. Please try again.")

    assert preds == ref["predictions"], (
        "The predictions differ from the reference! "
    )


def test_preprocessed_shape(trained_pipeline):
    pipe, X = trained_pipeline
    transformed = pipe[:-1].transform(X)
    shape = list(transformed.shape)

    ref = _load_ref("shape")
    if ref is None:
        _save_ref("shape", {"shape": shape})
        pytest.skip("The reference has been created. Please try again.")

    assert shape == ref["shape"], (
        f"The shape has changed: {shape} vs reference {ref['shape']}"
    )