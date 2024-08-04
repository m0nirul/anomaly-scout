import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class AnomalyDetector:
	def __init__(self, method='isolation_forest'):
		self.method = method
		if method == 'isolation_forest':
			self.model = IsolationForest(contamination=0.01)
		elif method == 'one_class_svm':
			self.model = OneClassSVM(kernel='rbf', gamma=0.1, nu=0.01)

	def detect(self, data):
		data = np.array(data).reshape(-1, 1)
		self.model.fit(data)
		anomalies = self.model.predict(data)
		return anomalies