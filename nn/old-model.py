import numpy as np
import matplotlib.pyplot as plt
import pickle
class ManualNeuralNetwork:
    def __init__(
        self, 
        input_dim, 
        hidden_dim, 
        output_dim, 
        learning_rate=0.001, 
        beta1=0.9, 
        beta2=0.999, 
        eps=1e-8
        ):
        self.W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2. / input_dim)
        self.b1 = np.zeros((hidden_dim, 1))
        self.W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2. / hidden_dim)
        self.b2 = np.zeros((output_dim, 1))

        # Adam params
        self.mW1, self.vW1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        self.mW2, self.vW2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        self.mb1, self.vb1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        self.mb2, self.vb2 = np.zeros_like(self.b2), np.zeros_like(self.b2)

        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 1  # timestep

    def relu(self, x):
        self.relu_mask = (x > 0).astype(float)
        return x * self.relu_mask

    def relu_backward(self, grad):
        return grad * self.relu_mask

    def softmax(self, x):
        exps = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exps / np.sum(exps, axis=0, keepdims=True)

    def forward(self, X):
        self.Z1 = self.W1 @ X + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def compute_loss(self, Y_pred, Y_true):
        Y_pred = np.clip(Y_pred, 1e-15, 1 - 1e-15)
        return -np.sum(Y_true * np.log(Y_pred)) / Y_true.shape[1]

    def backward(self, X, Y_true):
        m = X.shape[1]

        dZ2 = (self.A2 - Y_true) / m
        dW2 = dZ2 @ self.A1.T
        db2 = np.sum(dZ2, axis=1, keepdims=True)

        dA1 = self.W2.T @ dZ2
        dZ1 = self.relu_backward(dA1)
        dW1 = dZ1 @ X.T
        db1 = np.sum(dZ1, axis=1, keepdims=True)

        self._adam_update("W1", dW1)
        self._adam_update("b1", db1)
        self._adam_update("W2", dW2)
        self._adam_update("b2", db2)

        self.t += 1

    def _adam_update(self, name, grad):
        m, v = getattr(self, f"m{name}"), getattr(self, f"v{name}")
        m = self.beta1 * m + (1 - self.beta1) * grad
        v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)

        m_hat = m / (1 - self.beta1 ** self.t)
        v_hat = v / (1 - self.beta2 ** self.t)

        update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        param = getattr(self, name)
        setattr(self, name, param - update)
        setattr(self, f"m{name}", m)
        setattr(self, f"v{name}", v)

    def train(self, X, Y, X_val=None, Y_val=None, epochs=50, patience=5, verbose=True, plot=True):
        best_loss = float('inf')
        best_params = None
        wait = 0

        train_losses, val_losses = [], []
        train_accs, val_accs = [], []

        for epoch in range(epochs):
            Y_pred = self.forward(X)
            loss = self.compute_loss(Y_pred, Y)
            acc = np.mean(np.argmax(Y_pred, axis=0) == np.argmax(Y, axis=0))

            self.backward(X, Y)

            train_losses.append(loss)
            train_accs.append(acc)

            log = f"Epoch {epoch+1} - Loss: {loss:.4f} - Acc: {acc:.4f}"

            if X_val is not None and Y_val is not None:
                Y_val_pred = self.forward(X_val)
                val_loss = self.compute_loss(Y_val_pred, Y_val)
                val_acc = np.mean(np.argmax(Y_val_pred, axis=0) == np.argmax(Y_val, axis=0))
                val_losses.append(val_loss)
                val_accs.append(val_acc)
                log += f" - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}"

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_params = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(log)
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            if verbose:
                print(log)

        if best_params:
            self.W1, self.b1, self.W2, self.b2 = best_params

        if plot:
            self._plot_training(train_losses, val_losses, train_accs, val_accs)

    def _plot_training(self, train_losses, val_losses, train_accs, val_accs):
        epochs = range(1, len(train_losses) + 1)

        plt.figure(figsize=(14, 5))

        # Plot Loss
        plt.subplot(1, 2, 1)
        plt.plot(epochs, train_losses, label='Training Loss')
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.legend()

        # Plot Accuracy
        plt.subplot(1, 2, 2)
        plt.plot(epochs, train_accs, label='Training Accuracy')
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.title("Training Accuracy")
        plt.legend()

        plt.tight_layout()
        plt.show()

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=0)

    def predict_from_sentence(self, sentence, wv, label_encoder, selector=None, dim=100):
        # Preprocess & vectorize
        words = sentence.lower().split()
        vecs = [wv[w] for w in words if w in wv]
        if not vecs:
            return "Unknown"  # jika semua kata tidak dikenal
        vec = np.mean(vecs, axis=0).reshape(1, -1)

        # Feature selection if needed
        if selector:
            vec = selector.transform(vec)

        vec = vec.T  # Transpose to shape (dim, 1)

        # Predict and decode
        pred_idx = self.predict(vec)  # returns index
        return label_encoder.inverse_transform(pred_idx)[0]


    def predict_proba(self, X):
        return self.forward(X)
    def dump(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model dumped to {filename}")
