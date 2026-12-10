import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class SkewLogTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p to selected non-negative, right-skewed numeric columns."""
    def __init__(self, columns=None):
        self.columns = columns if columns is not None else []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy()
        for column in self.columns:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(lower=0)
                frame[column] = __import__("numpy").log1p(frame[column])
        return frame
