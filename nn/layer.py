import numpy as np

class Dense:
    def __init__(self, input_dim, output_dim):
        self.weights = np.random.randn(output_dim, input_dim) * np.sqrt(2. / input_dim)
        self.biases = np.zeros((output_dim, 1))
        self.input = None
        self.d_weights = None
        self.d_biases = None

    def forward(self, x):
        self.input = x
        return np.dot(self.weights, x) + self.biases

    def backward(self, grad_output):
        m = self.input.shape[1]
        self.d_weights = np.dot(grad_output, self.input.T) / m
        self.d_biases = np.sum(grad_output, axis=1, keepdims=True) / m
        return np.dot(self.weights.T, grad_output)
