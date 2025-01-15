from .preprocessor import preprocess
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.model = IsolationForest(contamination=contamination)

    def fit(self, data):
        data = preprocess(data)
        self.model.fit(data)

    def predict(self, data):
        data = preprocess(data)
        return self.model.predict(data)