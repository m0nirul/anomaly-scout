import pandas as pd
import numpy as np

def preprocess(data):
    if isinstance(data, pd.DataFrame):
        data = data.dropna()  # Drop rows with NaN values
        return data.values
    elif isinstance(data, np.ndarray):
        if np.isnan(data).any():
            raise ValueError("NaN values are not allowed in NumPy arrays")
        return data
    else:
        raise TypeError("Unsupported data type")