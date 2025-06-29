import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class TimeSeriesPreprocessor:
    def __init__(self, scale=True):
        self.scale = scale
        self.scaler = StandardScaler()

    def preprocess(self, data):
        if isinstance(data, pd.DataFrame):
            data = data.values
        elif not isinstance(data, np.ndarray):
            raise ValueError('Data must be a Pandas DataFrame or a NumPy array')
        if self.scale:
            return self.scaler.fit_transform(data)
        return data