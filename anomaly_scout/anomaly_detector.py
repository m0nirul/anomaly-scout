from .preprocessor import TimeSeriesPreprocessor
import pandas as pd
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self):
        self.preprocessor = TimeSeriesPreprocessor()
        self.model = IsolationForest(contamination=0.01)

    def detect_anomalies(self, data: pd.DataFrame) -> pd.Series:
        preprocessed_data = self.preprocessor.preprocess(data)
        self.model.fit(preprocessed_data)
        anomalies = self.model.predict(preprocessed_data)
        return pd.Series(anomalies, index=data.index).map({1: False, -1: True})