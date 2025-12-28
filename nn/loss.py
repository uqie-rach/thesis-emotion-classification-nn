import numpy as np

class CrossEntropy:
    def __call__(self, y_pred, y_true):
        self.y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
        self.y_true = y_true
        loss = -np.sum(y_true * np.log(self.y_pred)) / y_true.shape[1]
        return loss

    def backward(self):
        return (self.y_pred - self.y_true) / self.y_true.shape[1]
