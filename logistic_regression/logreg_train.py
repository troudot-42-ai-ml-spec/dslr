import pandas as pd
import numpy as np
import sys
from config import HOUSES_FEATURES
from logreg import LogisticRegression
from utils.parse import read_and_clean_data, standardize

if __name__  == '__main__':
    try:
        args: list[str] = sys.argv[1:]
        if len(args) != 1:
            raise Exception(f"Wrong number of args \nExample: {__file__} my_dataset_path.csv")

        df: pd.DataFrame = read_and_clean_data(args[0])
        y: np.ndarray = np.array(df.iloc[:, :1])

        for house, features in HOUSES_FEATURES.items():
            # Labelised dependant variable
            labelised_y: np.ndarray = (y == house).astype(int)
            labelised_y = np.array(labelised_y).reshape([len(labelised_y), 1])

            # Standardize independant variables
            tmp_df: pd.DataFrame | pd.Series | None = df[features]
            X: np.ndarray = standardize(tmp_df)

            # Train and save
            model = LogisticRegression()

            model.fit(X, labelised_y, model_name=house)
            model.save_model(f"{house}_model.pkl")
    except Exception as e:
        print(e)
