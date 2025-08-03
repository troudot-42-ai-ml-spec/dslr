import numpy as np
import pandas as pd

def read_and_clean_data(path: str) -> pd.DataFrame:
    with open(path, 'r') as dataset:
        df: pd.DataFrame = pd.read_csv(dataset)
        df.fillna(0, inplace=True)
        df = df.drop(columns=['Index', 'First Name', 'Last Name', 'Birthday', 'Best Hand'])
        return df

def standardize(df: pd.DataFrame | pd.Series | None) -> np.ndarray:
    tmp_X: np.ndarray = np.array(df)
    X: np.ndarray = (tmp_X - tmp_X.mean(axis=0)) / tmp_X.std(axis=0)
    return X
