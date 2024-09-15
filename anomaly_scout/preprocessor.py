import pandas as pd
from sklearn.preprocessing import StandardScaler

class TimeSeriesPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def preprocess(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input data must be a Pandas DataFrame")
        scaled_data = self.scaler.fit_transform(data)
        return pd.DataFrame(scaled_data, index=data.index, columns=data.columns)