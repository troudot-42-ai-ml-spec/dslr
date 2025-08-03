import pandas as pd
import numpy as np
import sys
from typing import Dict, List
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

        preds_y: Dict[str, np.ndarray] = {}

        for house, features in HOUSES_FEATURES.items():
            # Standardize independant variables
            tmp_df: pd.DataFrame | pd.Series | None = df[features]
            X: np.ndarray = standardize(tmp_df)

            # Load model and predict
            model = LogisticRegression.load_model(f"{house}_model.pkl")
            pred_y: np.ndarray = model.predict(X)
            preds_y[house] = pred_y

        # Select the model with the biggest confidence as house
        real_y: List[str] = []
        for probs in zip(*preds_y.values()):
            vals = np.array([p.item() for p in probs])
            real_y.append(list(HOUSES_FEATURES.keys())[int(np.argmax(vals))])

        df = pd.DataFrame(real_y)
        df.index.name = 'Index'
        df.columns = ['Hogwarts House']
        df.to_csv("houses.csv")
        print("✅ Predictions has been saved in houses.csv")
    except Exception as e:
        print(e)
