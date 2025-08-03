import numpy as np

def log_loss(y: np.ndarray, y_pred: np.ndarray) -> float:
    """
        Computes binary cross-entropy loss.
    """
    loss: float = np.sum((y * np.log(y_pred)) + ((1 - y) * np.log(1 - y_pred)))
    return (1/len(y)) * -loss
