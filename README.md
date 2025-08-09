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

## Example Usage
```python
import pandas as pd
from anomaly_scout import AnomalyDetector

# Generate sample data
data = pd.DataFrame({
    'timestamp': pd.date_range('2022-01-01', periods=100, freq='min'),
    'value': np.random.normal(size=100)
})

# Create an AnomalyDetector instance
detector = AnomalyDetector()

# Fit the model and detect anomalies
anomalies = detector.fit_detect(data)

print(anomalies)
```

## API Documentation
### AnomalyDetector
#### `__init__(self, contamination=0.01, sensitivity=1.0)`
- Initializes the AnomalyDetector instance.
- `contamination`: The proportion of outliers in the data.
- `sensitivity`: The sensitivity of the anomaly detection.

#### `fit_detect(self, data)`
- Fits the model to the data and detects anomalies.
- `data`: The input data.
- Returns: A boolean array indicating whether each data point is an anomaly.