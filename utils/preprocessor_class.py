"""
CropPreprocessor - End-to-end preprocessing class for the
Crop Recommendation project.

Encapsulates scaling, label encoding, and single-input preprocessing
into one serializable object.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


class CropPreprocessor:
    """All-in-one preprocessor: scaler + label encoder + column ordering."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.le = LabelEncoder()
        self.feature_columns = None
        self.label_mapping = None
        self._fitted = False

    # ----------------------------------------------------------
    def fit(self, X_train, y_train):
        """
        Fit scaler on X_train and label encoder on y_train.

        Parameters
        ----------
        X_train : pd.DataFrame or np.ndarray
        y_train : array-like of string labels
        """
        if isinstance(X_train, pd.DataFrame):
            self.feature_columns = X_train.columns.tolist()
            self.scaler.fit(X_train.values)
        else:
            self.scaler.fit(X_train)

        if not np.issubdtype(np.array(y_train).dtype, np.integer):
            self.le.fit(y_train)
        else:
            self.le.classes_ = np.array(
                sorted(set(y_train)), dtype=object
            )

        self.label_mapping = {
            int(code): name
            for code, name in zip(
                self.le.transform(self.le.classes_), self.le.classes_
            )
        }
        self._fitted = True
        return self

    # ----------------------------------------------------------
    def transform(self, X):
        """Scale features using the fitted scaler."""
        if isinstance(X, pd.DataFrame):
            return self.scaler.transform(X.values)
        return self.scaler.transform(X)

    # ----------------------------------------------------------
    def fit_transform(self, X_train, y_train):
        """Fit then transform X_train in one step."""
        self.fit(X_train, y_train)
        return self.transform(X_train)

    # ----------------------------------------------------------
    def inverse_transform_label(self, y_encoded):
        """Convert encoded integers back to crop names."""
        return self.le.inverse_transform(y_encoded)

    # ----------------------------------------------------------
    def preprocess_single_input(self, raw_dict):
        """
        Convert a raw input dict to a scaled numpy array (1, n_features).

        Parameters
        ----------
        raw_dict : dict  e.g. {'N':90, 'P':42, ...}
        """
        if self.feature_columns is None:
            raise ValueError("Preprocessor not fitted yet.")
        df = pd.DataFrame([raw_dict], columns=self.feature_columns)
        return self.scaler.transform(df.values)

    # ----------------------------------------------------------
    def save(self, path="models/crop_preprocessor.pkl"):
        """Serialize the entire preprocessor to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        size_kb = os.path.getsize(path) / 1024
        print(f"  [SAVE] CropPreprocessor --> {path}  ({size_kb:.1f} KB)")

    # ----------------------------------------------------------
    @classmethod
    def load(cls, path="models/crop_preprocessor.pkl"):
        """Load a saved preprocessor from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"  [LOAD] CropPreprocessor <-- {path}")
        return obj

    # ----------------------------------------------------------
    def __repr__(self):
        status = "fitted" if self._fitted else "not fitted"
        n_feat = len(self.feature_columns) if self.feature_columns else 0
        return f"CropPreprocessor({status}, features={n_feat})"
