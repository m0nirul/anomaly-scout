# Anomaly Scout
A Python library for detecting anomalies in time series data using machine learning algorithms.

## Features
- Automatic anomaly detection using Isolation Forest and One-Class SVM
- Support for multiple data formats, including Pandas DataFrames and NumPy arrays
- Configurable sensitivity and thresholding for custom anomaly detection

## Installation
```bash
pip install anomaly-scout
```

## Usage
```python
from anomaly_scout import AnomalyDetector
import pandas as pd
import numpy as np

# Generate sample data
data = pd.DataFrame(np.random.rand(100, 1), columns=['values'])

# Create an instance of AnomalyDetector
detector = AnomalyDetector()

# Fit the model and detect anomalies
anomalies = detector.fit_predict(data)

print(anomalies)
```

## API Documentation
### AnomalyDetector
- `__init__(self, method='isolation_forest', sensitivity=0.1)`: Initializes the AnomalyDetector instance.
- `fit(self, data)`: Fits the model to the given data.
- `predict(self, data)`: Predicts anomalies in the given data.
- `fit_predict(self, data)`: Fits the model and predicts anomalies in the given data.