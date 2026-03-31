import pytest
import numpy as np
import pandas as pd

from credit_predictor.preprocessors import (
    CategoricalImputer,
    NumericalImputer,
)
from credit_predictor.train_pipeline import build_pipeline

@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 50
    return pd.DataFrame({
        "age": np.random.randint(18, 70, n),
        "job": np.random.choice(["admin.", "technician", "unknown"], n),
        "marital": np.random.choice(["married", "single", "divorced"], n),
        "education": np.random.choice(["basic.4y", "high.school", "unknown"], n),
        "default": np.random.choice(["no", "yes", "unknown"], n),
        "housing": np.random.choice(["yes", "no", "unknown"], n),
        "loan": np.random.choice(["yes", "no"], n),
        "contact": np.random.choice(["cellular", "telephone"], n),
        "month": np.random.choice(["may", "jun", "jul"], n),
        "day_of_week": np.random.choice(["mon", "tue", "wed"], n),
        "duration": np.random.randint(0, 1000, n),
        "campaign": np.random.randint(1, 20, n),
        "pdays": np.random.choice([999, 3, 6, 12], n),
        "previous": np.random.randint(0, 5, n),
        "poutcome": np.random.choice(["nonexistent", "failure", "success"], n),
        "emp.var.rate": np.random.uniform(-3, 2, n),
        "cons.price.idx": np.random.uniform(92, 95, n),
        "cons.conf.idx": np.random.uniform(-50, -20, n),
        "euribor3m": np.random.uniform(0.5, 5, n),
        "nr.employed": np.random.uniform(4900, 5300, n),
    })


@pytest.fixture
def sample_labels():
    np.random.seed(42)
    return pd.Series(np.random.choice([0, 1], 50))



def test_categorical_imputer():
    df = pd.DataFrame({"job": ["admin.", np.nan, "technician"]})
    imputer = CategoricalImputer(variables=["job"], fill_value="Missing")
    result = imputer.fit_transform(df)

    assert result["job"].isnull().sum() == 0
    assert result.loc[1, "job"] == "Missing"



def test_numerical_imputer_uses_train_median():
    train = pd.DataFrame({"age": [10.0, 20.0, 30.0]})  # medián = 20
    test = pd.DataFrame({"age": [100.0, np.nan, 300.0]})

    imputer = NumericalImputer(variables=["age"])
    imputer.fit(train)
    result = imputer.transform(test)

    assert result.loc[1, "age"] == 20.0



def test_pipeline_fit_predict(sample_df, sample_labels):
    pipe = build_pipeline()
    pipe.fit(sample_df, sample_labels)
    preds = pipe.predict(sample_df)

    assert len(preds) == len(sample_df)
    assert set(preds).issubset({0, 1})