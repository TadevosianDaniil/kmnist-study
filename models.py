"""k-NN, one-vs-all perceptron and decision tree, written with NumPy."""
import numpy as np


class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X, batch=500):
        out, norms = [], (self.X ** 2).sum(1)
        for i in range(0, len(X), batch):
            B = X[i:i + batch]
            dist = (B ** 2).sum(1)[:, None] - 2 * B @ self.X.T + norms
            near = self.y[np.argpartition(dist, self.k, axis=1)[:, :self.k]]
            out.extend(np.bincount(row, minlength=10).argmax() for row in near)
        return np.array(out)


class Perceptron:
    """One weight vector per class, each updated on its own mistakes."""

    def __init__(self, lr=0.01, epochs=20, seed=0):
        self.lr, self.epochs, self.seed = lr, epochs, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        Xb = np.c_[X, np.ones(len(X))]
        targets = np.where(np.arange(10) == y[:, None], 1, -1)
        self.W = np.zeros((10, Xb.shape[1]))
        total = np.zeros_like(self.W)
        for _ in range(self.epochs):
            for i in rng.permutation(len(Xb)):
                wrong = targets[i] * (self.W @ Xb[i]) <= 0
                self.W[wrong] += self.lr * targets[i, wrong, None] * Xb[i]
                total += self.W
        self.W = total / (self.epochs * len(Xb))  # averaged perceptron
        return self

    def predict(self, X):
        return (np.c_[X, np.ones(len(X))] @ self.W.T).argmax(1)


class Tree:
    """Binary tree chosen by information gain over a few fixed thresholds."""

    def __init__(self, max_depth=10, thresholds=(0.1, 0.3, 0.5, 0.7)):
        self.max_depth, self.thresholds = max_depth, thresholds

    def fit(self, X, y):
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=10)
        if depth == self.max_depth or counts.max() == len(y):
            return int(counts.argmax())
        onehot = np.eye(10)[y]
        best_score, best = np.inf, None
        for t in self.thresholds:
            left = (X <= t).T.astype(float) @ onehot
            right = counts - left
            score = sum(_weighted_entropy(side) for side in (left, right))
            j = int(score.argmin())
            if score[j] < best_score and 0 < left[j].sum() < len(y):
                best_score, best = score[j], (j, t)
        if best is None:
            return int(counts.argmax())
        j, t = best
        mask = X[:, j] <= t
        return (j, t, self._grow(X[mask], y[mask], depth + 1),
                self._grow(X[~mask], y[~mask], depth + 1))

    def predict(self, X):
        def walk(node, x):
            while isinstance(node, tuple):
                j, t, low, high = node
                node = low if x[j] <= t else high
            return node
        return np.array([walk(self.root, x) for x in X])


def _weighted_entropy(counts):
    """Entropy of each row of class counts, weighted by the row total."""
    total = counts.sum(1, keepdims=True)
    p = counts / np.maximum(total, 1)
    return -total[:, 0] * (p * np.log2(np.where(p > 0, p, 1))).sum(1)
