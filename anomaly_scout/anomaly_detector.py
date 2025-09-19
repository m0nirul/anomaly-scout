import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
    """
    A class for detecting anomalies in time series data.
    """

    def __init__(self, method='isolation_forest', sensitivity=0.1):
        """
        Initialize the AnomalyDetector.

        Args:
            method (str): The method to use for anomaly detection. Can be 'isolation_forest' or 'one_class_svm'.
            sensitivity (float): The sensitivity of the anomaly detection algorithm.
        """
        self.method = method
        self.sensitivity = sensitivity
        self.model = self._create_model()

    def _create_model(self):
        if self.method == 'isolation_forest':
            return IsolationForest(contamination=self.sensitivity)
        elif self.method == 'one_class_svm':
            return OneClassSVM(nu=self.sensitivity)
        else:
            raise ValueError('Invalid method. Must be isolation_forest or one_class_svm.')

    def fit(self, data):
        """
        Fit the anomaly detection model to the data.

        Args:
            data (np.ndarray or pd.DataFrame): The data to fit the model to.
        """
        if isinstance(data, np.ndarray):
            self.model.fit(data)
        else:
            self.model.fit(data.values)

    def predict(self, data):
        """
        Predict whether the data is anomalous.

        Args:
            data (np.ndarray or pd.DataFrame): The data to predict.

        Returns:
            np.ndarray: An array of -1 and 1, where -1 indicates an anomaly.
        """
        if isinstance(data, np.ndarray):
            return self.model.predict(data)
        else:
            return self.model.predict(data.values)