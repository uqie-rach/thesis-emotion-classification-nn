import numpy as np

class SGD:
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate

    def update(self, layer):
        layer.weights -= self.lr * layer.d_weights
        layer.biases -= self.lr * layer.d_biases

class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.b1 = beta1
        self.b2 = beta2
        self.eps = epsilon
        self.t = 0
        self.m_w, self.v_w = {}, {}
        self.m_b, self.v_b = {}, {}

    def update(self, layer):
        if layer not in self.m_w:
            self.m_w[layer] = np.zeros_like(layer.weights)
            self.v_w[layer] = np.zeros_like(layer.weights)
            self.m_b[layer] = np.zeros_like(layer.biases)
            self.v_b[layer] = np.zeros_like(layer.biases)

        self.t += 1

        # Weights
        self.m_w[layer] = self.b1 * self.m_w[layer] + (1 - self.b1) * layer.d_weights
        self.v_w[layer] = self.b2 * self.v_w[layer] + (1 - self.b2) * (layer.d_weights ** 2)
        m_w_corr = self.m_w[layer] / (1 - self.b1 ** self.t)
        v_w_corr = self.v_w[layer] / (1 - self.b2 ** self.t)
        layer.weights -= self.lr * m_w_corr / (np.sqrt(v_w_corr) + self.eps)

        # Biases
        self.m_b[layer] = self.b1 * self.m_b[layer] + (1 - self.b1) * layer.d_biases
        self.v_b[layer] = self.b2 * self.v_b[layer] + (1 - self.b2) * (layer.d_biases ** 2)
        m_b_corr = self.m_b[layer] / (1 - self.b1 ** self.t)
        v_b_corr = self.v_b[layer] / (1 - self.b2 ** self.t)
        layer.biases -= self.lr * m_b_corr / (np.sqrt(v_b_corr) + self.eps)
