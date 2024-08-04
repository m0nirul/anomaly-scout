# Anomaly Scout
A Python library for detecting anomalies in time series data.

## Installation
To install, run `pip install -r requirements.txt`.

## Usage
```python
from anomaly_scout import AnomalyDetector
import numpy as np

# Generate sample data
np.random.seed(0)
data = np.random.randn(100)
data[50] = 10  # introduce an anomaly

detector = AnomalyDetector()
anomalies = detector.detect(data)
print(anomalies)
```