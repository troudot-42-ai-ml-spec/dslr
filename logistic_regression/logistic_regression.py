import pickle
import numpy as np
from typing import Self, Set

ATTRS: Set[str] = {'coef_', 'intercept_', 'n_features_in_', 'trained'}

class LogisticRegression:
    def __init__(self) -> None:
        """
            Initializes the Logistic Regression model.
        """
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0
        self.n_features_in_: int = 0
        self.trained: bool = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
            Predicts binary labels (0 or 1) for given input data.
        """
        raise NotImplementedError

    def __forward_propagation(self, X: np.ndarray) -> np.ndarray:
        """
            Performs forward propagation using the sigmoid activation.
        """
        raise NotImplementedError

    def __backward_propagation(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> None:
        """
            Performs backward propagation and updates coef_ and fit_intercept_.
        """
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, learning_rate: float = 0.1) -> None:
        """
            Trains the model using gradient descent.
        """
        if self.trained:
            raise Exception("The actual model as been already trained")
        for i in range(epochs):
            pred_y: np.ndarray = self.__forward_propagation(X)
            self.__backward_propagation(X, y, pred_y)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
            Computes accuracy of the model.
        """
        raise NotImplementedError

    def save_model(self, path: str='model.pkl') -> None:
        """
            Saves model weights and bias to a file using pickle.
        """
        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f)
        print('✅ Model succesfully saved !')

    @classmethod
    def load_model(cls, path: str) -> Self:
        """
            Load a model instance from given pickle file.
        """
        with open(path, 'rb') as f:
            l_model: dict = pickle.load(f)
        if ATTRS != set(l_model.keys()):
            raise Exception("The model .pkl is incorrect!")

        obj: Self = cls()
        obj.coef_ = l_model['coef_']
        obj.intercept_ = l_model['intercept_']
        obj.n_features_in_ = l_model['n_features_in_']
        obj.trained = l_model['trained']
        return obj

    @classmethod
    def from_model(cls, coef: np.ndarray, intercept: float) -> Self:
        """
            Creates a model instance from given weights and bias.
        """
        obj: Self = cls()
        obj.coef_ = coef
        obj.intercept_ = intercept
        obj.n_features_in_ = coef.shape[-1]
        obj.trained = True
        return obj

    def __str__(self) -> str:
        return f"Coef: {self.coef_}\nFit_intercept: {self.intercept_}\nN. of features:{self.n_features_in_}\n"

    def __repr__(self) -> str:
        return f"LogisticRegression(coef_={self.coef_}, fit_intercept_={self.intercept_}, n_feaatures_in_={self.n_features_in_})"

    # def __dict__(self) -> dict:
    #     return {}
