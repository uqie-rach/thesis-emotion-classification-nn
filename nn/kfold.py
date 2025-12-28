import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE

from nn.model import ManualNeuralNetwork


class KFoldEvaluator:
    def __init__(
        self,
        X_vec,
        y_int,
        label_encoder,
        k=5,
        input_dim=100,
        hidden_dim=64,
        epochs=100,
        patience=5,
        learning_rate=0.001,
        use_smote=False,
        use_fs=False,
        fs_k=50,
        seed=42
    ):
        self.X_vec = X_vec
        self.y_int = y_int
        self.le = label_encoder
        self.k = k
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.use_smote = use_smote
        self.use_fs = use_fs
        self.fs_k = fs_k
        self.seed = seed

        self.accs = []
        self.f1s = []
        self.fold_reports = []

    def one_hot_encode(self, labels, num_classes):
        encoded = np.zeros((len(labels), num_classes))
        for i, label in enumerate(labels):
            encoded[i, label] = 1
        return encoded.T  # shape: (num_classes, N)

    def evaluate(self):
        skf = StratifiedKFold(n_splits=self.k, shuffle=True, random_state=self.seed)

        for fold, (train_idx, val_idx) in enumerate(skf.split(self.X_vec, self.y_int)):
            print(f"\n📘 Fold {fold+1}/{self.k}")

            X_train, X_val = self.X_vec[train_idx], self.X_vec[val_idx]
            y_train_idx, y_val_idx = self.y_int[train_idx], self.y_int[val_idx]

            if self.use_smote:
                print("🔄 Applying SMOTE...")
                smote = SMOTE(random_state=self.seed)
                X_train, y_train_idx = smote.fit_resample(X_train, y_train_idx)

            if self.use_fs:
                print(f"🔍 Applying Feature Selection: top {self.fs_k}")
                selector = SelectKBest(score_func=f_classif, k=self.fs_k)
                X_train = selector.fit_transform(X_train, y_train_idx)
                X_val = selector.transform(X_val)
                self.input_dim = self.fs_k

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train).T
            X_val = scaler.transform(X_val).T

            y_train = self.one_hot_encode(y_train_idx, len(self.le.classes_))
            y_val = self.one_hot_encode(y_val_idx, len(self.le.classes_))

            model = ManualNeuralNetwork(
                input_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                output_dim=len(self.le.classes_),
                learning_rate=self.learning_rate
            )

            model.train(X_train, y_train, X_val, y_val,
                        epochs=self.epochs, patience=self.patience, verbose=False)

            y_pred = model.predict(X_val)
            y_true = np.argmax(y_val, axis=0)

            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average="macro")

            self.accs.append(acc)
            self.f1s.append(f1)

            report = classification_report(
                y_true, y_pred, target_names=self.le.classes_, zero_division=0
            )
            self.fold_reports.append(report)

            print(f"✅ Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")

    def plot_scores(self):
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(range(1, self.k + 1), self.accs, marker='o', label='Accuracy')
        plt.title("Accuracy per Fold")
        plt.xlabel("Fold")
        plt.ylabel("Accuracy")
        plt.grid()

        plt.subplot(1, 2, 2)
        plt.plot(range(1, self.k + 1), self.f1s, marker='o', color='orange', label='F1-Score')
        plt.title("Macro F1-Score per Fold")
        plt.xlabel("Fold")
        plt.ylabel("Macro F1")
        plt.grid()

        plt.tight_layout()
        plt.show()

    def print_reports(self):
        print("\n🧾 Classification Reports:")
        for i, report in enumerate(self.fold_reports):
            print(f"\n📄 Fold {i+1} Report:\n{report}")

        print("\n📊 Summary:")
        print(f"Avg Accuracy: {np.mean(self.accs):.4f} ± {np.std(self.accs):.4f}")
        print(f"Avg Macro F1: {np.mean(self.f1s):.4f} ± {np.std(self.f1s):.4f}")
