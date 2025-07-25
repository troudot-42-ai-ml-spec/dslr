import numpy as np
# import pickle #for load and dump of model into pkl file

class LogisticRegression:
    def __init__(self):
        """
            Initializes the Logistic Regression model with default coef_ and fit_intercept_.
        """
        self.coef_: np.ndarray = np.zeros(0)
        self.intercept_: float = 0
        self.n_features_in_: int = 0

    def log_loss(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """
            Computes binary cross-entropy loss.
        """
        raise NotImplementedError

    def forward_propagation(self, X: np.ndarray) -> np.ndarray:
        """
            Performs forward propagation using the sigmoid activation.
        """
        raise NotImplementedError

    def backward_propagation(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> None:
        """
            Performs backward propagation and updates coef_ and fit_intercept_.
        """
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
            Predicts binary labels (0 or 1) for given input data.
        """
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, learning_rate: float = 0.1) -> None:
        """
            Trains the model using gradient descent.
        """
        raise NotImplementedError

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
            Computes accuracy of the model.
        """
        raise NotImplementedError

    def save_model(self, path: str) -> None:
        """
            Saves model weights and bias to a file using pickle.
        """
        raise NotImplementedError

    @classmethod
    def from_model(cls, coef: np.ndarray, intercept: float):
        obj = cls()
        obj.coef_ = coef
        obj.intercept_ = intercept
        obj.n_features_in_ = coef.shape[-1]
        return obj

    def __str__(self):
        return f"Coef: {self.coef_}\nFit_intercept: {self.intercept_}\nN. of features={self.n_features_in_}\n"

    def __repr__(self):
        return f"LogisticRegression(coef_={self.coef_}, fit_intercept_={self.intercept_}, n_feaatures_in_={self.n_features_in_})"
