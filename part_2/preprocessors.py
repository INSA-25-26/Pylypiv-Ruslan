import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CategoricalImputer(BaseEstimator, TransformerMixin):

    def __init__(self, variables, imputation = "Missing"):
        self.variables = variables
        self.na_label = imputation

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X =X.copy()

        for variable in self.variables:
            X[variable] = X[variable].fillna(self.na_label, inplace=True)
        return X


class SimpleImputer(BaseEstimator, TransformerMixin):
    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.means_ =  X[self.variables].mean().to_dict()
        return self

    def transform(self,X):
        X = X.copy()
        for variable in self.variables:
            X[variable] = X[variable].fillna(self.means_[variable], inplace=True)
        return X