import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import time

class NeuralNetworkTwoHidden:
    def __init__(self, input_dim=100, hidden1=24, hidden2=12, output_dim=6, 
                 learning_rate=0.001, patience=5, batch_size=64, min_delta=1e-4):

        self.lr = learning_rate
        self.patience = patience
        self.batch_size = batch_size
        self.min_delta = min_delta
        
        # Xavier initialization
        self.W1 = np.random.randn(hidden1, input_dim) * np.sqrt(1. / input_dim)
        self.b1 = np.zeros((hidden1, 1))
        
        self.W2 = np.random.randn(hidden2, hidden1) * np.sqrt(1. / hidden1)
        self.b2 = np.zeros((hidden2, 1))
        
        self.W3 = np.random.randn(output_dim, hidden2) * np.sqrt(1. / hidden2)
        self.b3 = np.zeros((output_dim, 1))

    # -------------------- Activation functions --------------------
    def relu(self, Z): 
        return np.maximum(0, Z)
    
    def relu_deriv(self, Z): 
        return (Z > 0).astype(float)

    def softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return expZ / np.sum(expZ, axis=0, keepdims=True)

    # -------------------- Forward pass --------------------
    def forward(self, X):
        self.Z1 = self.W1.dot(X) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.W2.dot(self.A1) + self.b2
        self.A2 = self.relu(self.Z2)

        self.Z3 = self.W3.dot(self.A2) + self.b3
        self.A3 = self.softmax(self.Z3)
        return self.A3

    # -------------------- Backward pass --------------------
    def backward(self, X, Y, output):
        m = X.shape[1]

        dZ3 = output - Y
        dW3 = (1/m) * dZ3.dot(self.A2.T)
        db3 = (1/m) * np.sum(dZ3, axis=1, keepdims=True)
        
        dA2 = self.W3.T.dot(dZ3)
        dZ2 = dA2 * self.relu_deriv(self.Z2)
        dW2 = (1/m) * dZ2.dot(self.A1.T)
        db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)

        dA1 = self.W2.T.dot(dZ2)
        dZ1 = dA1 * self.relu_deriv(self.Z1)
        dW1 = (1/m) * dZ1.dot(X.T)
        db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)

        # Update weights
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    # -------------------- Loss --------------------
    def compute_loss(self, Y_pred, Y_true):
        Y_pred = np.clip(Y_pred, 1e-15, 1 - 1e-15)
        return -np.sum(Y_true * np.log(Y_pred)) / Y_true.shape[1]

    # -------------------- Training --------------------
    def train(self, X, Y, X_val=None, Y_val=None, epochs=50, verbose=True, plot=True):
        start_time = time.perf_counter()
        m = X.shape[1]

        best_val_loss = np.inf
        no_improve = 0
        best_params = None

        train_losses, val_losses = [], []
        train_accs, val_accs = [], []

        for epoch in range(epochs):
            # Shuffle per epoch
            perm = np.random.permutation(m)
            X = X[:, perm]
            Y = Y[:, perm]

            batch_losses, batch_accs = [], []

            # Mini-batch
            for i in range(0, m, self.batch_size):
                X_batch = X[:, i:i+self.batch_size]
                Y_batch = Y[:, i:i+self.batch_size]

                output = self.forward(X_batch)
                self.backward(X_batch, Y_batch, output)

                loss = -np.mean(Y_batch * np.log(output + 1e-9))
                preds = np.argmax(output, axis=0)
                labels = np.argmax(Y_batch, axis=0)
                acc = np.mean(preds == labels)

                batch_losses.append(loss)
                batch_accs.append(acc)

            # Rekap epoch
            epoch_loss = np.mean(batch_losses)
            epoch_acc = np.mean(batch_accs)
            train_losses.append(epoch_loss)
            train_accs.append(epoch_acc)

            log = f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}"

            # -------------------- Validation --------------------
            if X_val is not None and Y_val is not None:
                val_out = self.forward(X_val)
                val_loss = -np.mean(Y_val * np.log(val_out + 1e-9))
                val_preds = np.argmax(val_out, axis=0)
                val_acc = np.mean(val_preds == np.argmax(Y_val, axis=0))

                val_losses.append(val_loss)
                val_accs.append(val_acc)

                log += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"

                # -------------------- Early Stopping (RAW VAL LOSS) --------------------
                if val_loss < best_val_loss - self.min_delta:
                    best_val_loss = val_loss
                    no_improve = 0
                    best_params = (
                        self.W1.copy(), self.b1.copy(),
                        self.W2.copy(), self.b2.copy(),
                        self.W3.copy(), self.b3.copy()
                    )
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        print(f"\n⏹️ Early stopping triggered at epoch {epoch+1} (no improvement in val loss)")
                        break

            if verbose:
                print(log)

        # Waktu training
        end_time = time.perf_counter()
        self.training_time = end_time - start_time
        print(f"\n✅ Training completed in {self.training_time:.2f} seconds "
              f"({(self.training_time/60):.2f} minutes) at epoch {epoch+1}.")

        # Restore best weights
        if best_params is not None:
            (self.W1, self.b1,
             self.W2, self.b2,
             self.W3, self.b3) = best_params

        # Plot
        if plot:
            self.plot_training(train_losses, val_losses, train_accs, val_accs)

    # -------------------- Prediction --------------------
    def predict(self, X):
        return np.argmax(self.forward(X), axis=0)

    # -------------------- Plotting --------------------
    def plot_training(self, train_losses, val_losses, train_accs, val_accs):
        epochs = range(1, len(train_losses) + 1)

        plt.figure(figsize=(14, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, train_losses, label='Train Loss')
        # if val_losses:
        #     plt.plot(epochs, val_losses, label='Val Loss')
        plt.xlabel("Epochs"); plt.ylabel("Loss"); plt.title("Loss"); plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, train_accs, label='Train Acc')
        # if val_accs:
        #     plt.plot(epochs, val_accs, label='Val Acc')
        plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.title("Accuracy"); plt.legend()

        plt.tight_layout()
        plt.show()

    # -------------------- Confusion Matrix --------------------
    def confusion_matrix(self, y_true, y_pred, le):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()

