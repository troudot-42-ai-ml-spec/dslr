import pandas as pd
import numpy as np
import sys
from sklearn.model_selection import train_test_split
from typing import Dict, List
from config import HOUSES_FEATURES
from logreg import LogisticRegression
from utils.parse import read_and_clean_data, standardize

train_datasets: Dict[str, np.ndarray] = {}
test_datasets: Dict[str, np.ndarray] = {}

if __name__  == '__main__':
    try:
        args: list[str] = sys.argv[1:]
        if len(args) != 1:
            raise Exception(f"Wrong number of args \nExample: {__file__} my_dataset_path.csv")

        df: pd.DataFrame = read_and_clean_data(args[0])
        y: np.ndarray = np.array(df.iloc[:, :1])

        X_train, X_test, y_train, y_test = train_test_split(
            df, y, test_size=0.2, random_state=42)
        df_X_train, df_X_test = pd.DataFrame(X_train), pd.DataFrame(X_test)
        y_train, y_test= np.array(y_train), np.array(y_test)

        for house, features in HOUSES_FEATURES.items():
            # Train Dataset
            train_df: pd.DataFrame | pd.Series | None = df_X_train[features]
            x_train: np.ndarray = standardize(train_df)
            # Test Dataset
            test_df: pd.DataFrame | pd.Series | None = df_X_test[features]
            x_test: np.ndarray = standardize(test_df)
            train_datasets[house] = x_train
            test_datasets[house] = x_test

        models: Dict[str, LogisticRegression] = {}
        for house, features in HOUSES_FEATURES.items():
            # Labelised dependant variable
            labelised_y: np.ndarray = (y_train == house).astype(int)
            labelised_y = np.array(labelised_y).reshape([len(labelised_y), 1])
            # Train and save
            model = LogisticRegression()
            model.fit(train_datasets[house], labelised_y, model_name=house)
            models[house] = model

        preds_y: Dict[str, np.ndarray] = {}
        for house, features in HOUSES_FEATURES.items():
            # Load model and predict
            model = models[house]
            pred_y: np.ndarray = model.predict(test_datasets[house])
            preds_y[house] = pred_y

        # Select the model with the biggest confidence as house
        real_y: List[str] = []
        for probs in zip(*preds_y.values()):
            vals = np.array([p.item() for p in probs])
            real_y.append(list(HOUSES_FEATURES.keys())[int(np.argmax(vals))])

        real_y_arr: np.ndarray = np.array(real_y).reshape(y_test.shape)
        accuracy: float = (real_y_arr == y_test).mean()
        print(f"The accuracy of the one vs rest is: {accuracy:.2%}")

    except Exception as e:
        print(e)
