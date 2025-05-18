import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
    def __init__(self, algorithm='isolation_forest', contamination=0.01):
        self.algorithm = algorithm
        if algorithm == 'isolation_forest':
            self.model = IsolationForest(contamination=contamination)
        elif algorithm == 'one_class_svm':
            self.model = OneClassSVM(nu=contamination)
        else:
            raise ValueError('Unsupported algorithm')

    def fit(self, data):
        if self.algorithm == 'isolation_forest':
            self.model.fit(data)
        elif self.algorithm == 'one_class_svm':
            self.model.fit(data)

    def predict(self, data):
        return self.model.predict(data)