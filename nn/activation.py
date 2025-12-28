import numpy as np

class ReLU:
    def __call__(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_output):
        return grad_output * self.mask

class Softmax:
    def __call__(self, x):
        exps = np.exp(x - np.max(x, axis=0, keepdims=True))
        self.out = exps / np.sum(exps, axis=0, keepdims=True)
        return self.out

    def backward(self, grad_output):
        return grad_output  # asumsi CrossEntropy sudah handle
