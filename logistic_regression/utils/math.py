import numpy as np

def sigmoid(X: np.ndarray, coef: np.ndarray, intercept: float) -> float:
    """
        Computes sigmoid mathematical function
    """
    raise NotImplementedError

def dot(W: np.ndarray, X: np.ndarray) -> float:
    """
        Computes dot product between two matrix vectors.
    """
    if W.shape != X.shape:
       raise Exception(f"Shape Mismatch W:{W.shape} X:{X.shape}")
    return np.sum([w1 * x1 for w1, x1 in zip(W, X)])
