import pandas as pd
import numpy as np

def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    if data.isnull().values.any():
        data.fillna(data.mean(), inplace=True)
    return data