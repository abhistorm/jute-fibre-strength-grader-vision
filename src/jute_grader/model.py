"""NumPy MLP grader from scratch: standardisation, one tanh hidden layer,
softmax cross-entropy, Adam optimiser, analytic backprop (gradient-checked
in the tests)."""
from __future__ import annotations

import numpy as np


class MLPGrader:
    def __init__(self, n_features: int, n_classes: int = 5, hidden: int = 48,
                 seed: int = 0, l2: float = 1e-4):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_features), (n_features, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.l2 = l2
        self.mean_ = np.zeros(n_features)
        self.scale_ = np.ones(n_features)
        self.history_: list[float] = []

    # -- forward / loss -------------------------------------------------
    def _forward(self, X: np.ndarray):
        Xs = (X - self.mean_) / self.scale_
        h = np.tanh(Xs @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return Xs, h, probs

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray):
        n = len(X)
        Xs, h, probs = self._forward(X)
        eps = 1e-12
        loss = -np.log(probs[np.arange(n), y] + eps).mean()
        loss += self.l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        gW2 = h.T @ dlogits + 2 * self.l2 * self.W2
        gb2 = dlogits.sum(axis=0)
        dh = (dlogits @ self.W2.T) * (1.0 - h ** 2)
        gW1 = Xs.T @ dh + 2 * self.l2 * self.W1
        gb1 = dh.sum(axis=0)
        return float(loss), (gW1, gb1, gW2, gb2)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.loss_and_grads(X, y)[0]

    # -- training --------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 400,
            lr: float = 0.01, X_val=None, y_val=None) -> "MLPGrader":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=int)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-9
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        best_val, best_params, patience = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            loss, grads = self.loss_and_grads(X, y)
            self.history_.append(loss)
            for i in range(4):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                m_hat = m[i] / (1 - 0.9 ** epoch)
                v_hat = v[i] / (1 - 0.999 ** epoch)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            self.W1, self.b1, self.W2, self.b2 = params
            if X_val is not None and epoch % 10 == 0:
                val_acc = (self.predict(X_val) == y_val).mean()
                if val_acc > best_val:
                    best_val, patience = val_acc, 0
                    best_params = [p.copy() for p in params]
                else:
                    patience += 1
                    if patience >= 12:
                        break
        if best_params is not None:
            self.W1, self.b1, self.W2, self.b2 = best_params
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(X, dtype=float))[2]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
