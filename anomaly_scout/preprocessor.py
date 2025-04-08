import pandas as pd
import numpy as np
from typing import Union

def preprocess_data(data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        data = data.values
    data = np.nan_to_num(data)
    return data
