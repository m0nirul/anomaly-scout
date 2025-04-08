from .preprocessor import preprocess_data
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
    def __init__(self, method: str = 'isolation_forest'):
        self.method = method
        if method == 'isolation_forest':
            self.model = IsolationForest()
        elif method == 'one_class_svm':
            self.model = OneClassSVM()
        else:
            raise ValueError('Invalid method')

    def fit(self, data: np.ndarray):
        data = preprocess_data(data)
        self.model.fit(data)

    def predict(self, data: np.ndarray):
        data = preprocess_data(data)
        return self.model.predict(data)
