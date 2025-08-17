import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin

def custom_binning(x):
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0].to_numpy()  # first column as 1D numpy array
    elif isinstance(x, pd.Series):
        x = x.to_numpy()              # convert Series to 1D numpy array
    elif isinstance(x, np.ndarray):
        x = x.ravel()                 # flatten any 2D array to 1D
    else:
        raise ValueError("Unexpected input type for custom_binning")

    # Apply pd.cut
    binned = pd.cut(x, bins=9, labels=False)

    # Return 2D array for scikit-learn
    return np.array(binned).reshape(-1, 1)

class MultiColumnLabelEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.encoders = {}
    
    def fit(self, X, y=None):
        X = np.array(X)   # ensure numpy
        for i in range(X.shape[1]):
            le = LabelEncoder()
            le.fit(X[:, i].astype(str))
            self.encoders[i] = le
        return self
    
    def transform(self, X):
        X = np.array(X)
        output = X.copy()
        for i, le in self.encoders.items():
            output[:, i] = le.transform(X[:, i].astype(str))
        return output

class CoxPHWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, duration_col='duration', event_col='event', feature_names=None):
        self.duration_col = duration_col
        self.event_col = event_col
        self.feature_names = feature_names
        self.model = CoxPHFitter()
        self.is_fitted_ = False  # track fitting

    def fit(self, X, y):
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)
        df = X.copy()
        df[self.duration_col] = y[self.duration_col].values
        df[self.event_col] = y[self.event_col].values
        self.model.fit(df, duration_col=self.duration_col, event_col=self.event_col)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if not self.is_fitted_:
            raise RuntimeError("Call 'fit' first before using 'predict'.")
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)
        return self.model.predict_partial_hazard(X)

    #  Add this missing method
    def predict_partial_hazard(self, X):
        if not self.is_fitted_:
            raise RuntimeError("Call 'fit' first before using 'predict_partial_hazard'.")
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)
        return self.model.predict_partial_hazard(X)
