from .preprocessor import TimeSeriesPreprocessor
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
    def __init__(self, method='isolation_forest', contamination=0.01):
        self.method = method
        self.contamination = contamination
        self.preprocessor = TimeSeriesPreprocessor()
        self.model = self._get_model()

    def _get_model(self):
        if self.method == 'isolation_forest':
            return IsolationForest(contamination=self.contamination)
        elif self.method == 'one_class_svm':
            return OneClassSVM(nu=self.contamination)
        else:
            raise ValueError('Invalid method')

    def fit_predict(self, data):
        data = self.preprocessor.preprocess(data)
        return self.model.fit_predict(data)