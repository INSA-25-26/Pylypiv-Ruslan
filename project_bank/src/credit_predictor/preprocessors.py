import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CategoricalImputer(BaseEstimator, TransformerMixin):

    def __init__(self, variables=None, fill_value="Missing"):
        self.variables = variables
        self.fill_value = fill_value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for variable in self.variables:
            X[variable] = X[variable].fillna(self.fill_value)
        return X

class NumericalImputer(BaseEstimator, TransformerMixin):
    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.medians_ = X[self.variables].median().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for variable in self.variables:
            X[variable] = X[variable].fillna(self.medians_[variable])
        return X

class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, columns= None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        columns_to_drop = [c for c in self.columns if c in X.columns]
        return X.drop(columns=columns_to_drop)

class UnknownToNaN(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X= X.copy()
        return X.replace("unknown", np.nan)



class OneHotEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, variables=None):
        self.variables = variables

    def fit(self, X, y=None):
        self.dummy_columns_ = pd.get_dummies(
            X[self.variables],
            columns=self.variables,
            drop_first=True
        ).columns.tolist()
        return self

    def transform(self, X):
        X = X.copy()
        X = pd.get_dummies(X, columns=self.variables, drop_first=True)

        for col in self.dummy_columns_:
            if col not in X.columns:
                X[col] = 0
        extra_cols = [c for c in X.columns if c not in self.dummy_columns_ and c not in self.variables]
        X = X[extra_cols + self.dummy_columns_]
        return X
