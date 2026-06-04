"""
Input preprocessing utility for the Crop Recommendation project.
Converts raw user input into a scaled numpy array ready for prediction.
"""

import pandas as pd
import numpy as np


def preprocess_input(raw_input_dict, scaler, feature_columns):
    """
    Take a raw input dictionary, convert to DataFrame in correct
    column order, apply the fitted scaler, and return a scaled
    numpy array ready for model prediction.

    Parameters
    ----------
    raw_input_dict : dict
        e.g. {'N': 90, 'P': 42, 'K': 43, 'temperature': 20.8,
               'humidity': 82.0, 'ph': 6.5, 'rainfall': 202.9}
    scaler : fitted sklearn scaler (StandardScaler or MinMaxScaler)
    feature_columns : list[str]
        Ordered list of feature column names matching the scaler.

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    df = pd.DataFrame([raw_input_dict], columns=feature_columns)
    scaled = scaler.transform(df.values)
    return scaled
