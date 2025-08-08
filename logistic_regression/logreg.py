import pickle
import numpy as np
from typing import Self
from utils.metrics import log_loss
from config import ATTRS, BATCH_SIZE, GRADIENT_TYPE, LEARNING_RATE, EPOCHS

class LogisticRegression:

    def __init__(self) -> None:
        """
            Initializes the Logistic Regression model.
        """
        self.coef_: np.ndarray = np.zeros(0)
        self.intercept_: float = 0
        self.n_features_in_: int = 0
        self.trained: bool = False
        self.epochs: int = EPOCHS
        self.learning_rate: float = LEARNING_RATE
        self.batch_size: int = BATCH_SIZE
        self.gradient_type: int = GRADIENT_TYPE

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
            Performs predictions using the sigmoid.
        """
        if X.shape[-1] != self.coef_.shape[0]:
            raise Exception(f"Shapes mismatch:\nModel features: {self.coef_.shape[0]}\nYour dataset features: {X.shape[-1]}")
        Z: np.ndarray = X @ self.coef_ + self.intercept_
        y_pred: np.ndarray = 1 / (1 + np.exp(-Z))
        return y_pred.reshape([X.shape[0], 1])

    def __forward_propagation(self, X: np.ndarray) -> np.ndarray:
        """
            Alias to predict.
        """
        return self.predict(X)

    def __backward_propagation(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> None:
        """
            Performs backward propagation and updates coef_ and fit_intercept_.
        """
        m: int = X.shape[0]
        if self.gradient_type == 3:
            w_gradient: np.ndarray = (y_pred - y) * X.T
            b_gradient: float = y_pred - y
        else:   
            w_gradient: np.ndarray = (1/m) * (X.T @ (y_pred - y))
            b_gradient: float = (1/m) * np.sum(y_pred - y)
        self.coef_ -= self.learning_rate * w_gradient
        self.intercept_ -= self.learning_rate * b_gradient

    def fit(self, X: np.ndarray, y: np.ndarray, model_name: str='') -> None:
        """
            Trains the model using gradient descent.
        """
        if self.trained:
            raise Exception("The actual model has already been trained")
        m: int = X.shape[0]
        self.n_features_in_ = X.shape[-1]
        self.coef_ = np.zeros([X.shape[-1], 1])
        for i in range(self.epochs):
            print(f"Fit ({model_name}): {i+1}/{self.epochs} epochs", end="\r")
            if self.gradient_type == 1:
                pred_y: np.ndarray = self.__forward_propagation(X)
                self.__backward_propagation(X, y, pred_y)
            elif self.gradient_type == 2:
                indices = np.arange(m)
                np.random.shuffle(indices)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                for j in range(0, m, self.batch_size):
                    X_batch = X_shuffled[j:j + self.batch_size]
                    y_batch = y_shuffled[j:j + self.batch_size]
                    pred_y: np.ndarray = self.__forward_propagation(X_batch)
                    self.__backward_propagation(X_batch, y_batch, pred_y)
            elif self.gradient_type == 3:
                indices = np.arange(m)
                np.random.shuffle(indices)
                for j in indices:
                    x_j = X[[j]]
                    y_j = y[[j]]
                    pred_y: np.ndarray = self.__forward_propagation(x_j)
                    self.__backward_propagation(x_j, y_j, pred_y)
            else:
                print('❌ Select a supported gradient method in the config.py file.')
                exit(1)
        print('\n')
        self.trained = True

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """
            Computes accuracy of the model.
        """
        if not self.trained:
            raise Exception("The actual model isn't trained")
        if X_test.shape[-1] != self.coef_.shape[0]:
            raise Exception(f"Shapes mismatch:\n Model features: {self.coef_.shape[0]}\nYour dataset features: {X_test.shape[-1]}")
        y_pred_test: np.ndarray = self.__forward_propagation(X_test)
        correct = incorrect = 0
        for y_pred, y_true in zip(y_pred_test, y_test):
            if y_true == 1 and y_pred > 0.5 or y_true == 0 and y_pred < 0.5:
                correct += 1
            else:
                incorrect += 1
        score: float = correct / (correct + incorrect)
        print(f"The accuracy score is: {score:.2%}\t{'👍✨tooning✨👍' if score > 0.98 else '👎'}")

    def save_model(self, path: str='model.pkl') -> None:
        """
            Saves model weights and bias to a file using pickle.
        """
        if not self.trained:
            raise Exception("The actual model isn't trained")

        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f)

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
        return f"Coef: {self.coef_}\nFit_intercept: {self.intercept_}\nN. of features:{self.n_features_in_}\nTrained:{self.trained}"

    def __repr__(self) -> str:
        return f"LogisticRegression(coef_={self.coef_}, fit_intercept_={self.intercept_}, n_feaatures_in_={self.n_features_in_})\nTrained:{self.trained}"

    # def __dict__(self) -> dict:
    #     return {}
