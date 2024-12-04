import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
    def __init__(self, method='isolation_forest', contamination=0.01):
        self.method = method
        self.contamination = contamination
        self.model = None

    def fit(self, X):
        if self.method == 'isolation_forest':
            self.model = IsolationForest(contamination=self.contamination, n_estimators=100, random_state=42)
            self.model.fit(X)
        elif self.method == 'one_class_svm':
            self.model = OneClassSVM(kernel='rbf', gamma=0.1, nu=self.contamination)
            self.model.fit(X)

    def predict(self, X):
        if self.model is None:
            raise ValueError('Model not trained')
        return self.model.predict(X)
