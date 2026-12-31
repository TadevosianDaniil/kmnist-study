"""Run every experiment, save results.json and figures, then build the dashboard."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, adjusted_rand_score

import dashboard
import data
from augment import augment
from cnn import CNN
from clustering import cluster
from models import KNN, Perceptron, Tree

SIZES = [50, 100, 500, 1000]   # training images per class
SEEDS = [0, 1, 2]


def logreg(C=0.1):
    return LogisticRegression(C=C, max_iter=200)


GRID = {
    "k-NN": (KNN, "k", [1, 3, 5, 7]),
    "Perceptron": (Perceptron, "epochs", [5, 10, 20]),
    "Tree": (Tree, "max_depth", [10, 14, 18]),
    "Logistic regression": (logreg, "C", [0.01, 0.1, 1]),
}


def main():
    X, y, X_test, y_test = data.load()
    order = np.random.default_rng(42).permutation(len(X))
    val, pool = order[:5000], order[5000:]

    X_tune, y_tune = data.balanced(X[pool], y[pool], 500, seed=42)
    makers = {}
    for name, (cls, param, values) in GRID.items():
        scores = [(cls(**{param: v}).fit(X_tune, y_tune).predict(X[val]) == y[val]).mean()
                  for v in values]
        best = values[int(np.argmax(scores))]
        print(f"{name}: {param} = {best}")
        makers[name] = lambda seed, c=cls, p=param, v=best: c(**{p: v})
    makers["CNN"] = lambda seed: CNN(seed=seed)

    names = list(makers) + ["Logistic regression + augmentation", "CNN + augmentation"]
    results = {n: [[] for _ in SIZES] for n in names}
    best_acc, best_name, best_pred = 0, None, None
    for s, size in enumerate(SIZES):
        for seed in SEEDS:
            plain = data.balanced(X[pool], y[pool], size, seed)
            extra = augment(*plain, seed=seed)
            for name in names:
                base = name.replace(" + augmentation", "")
                Xs, ys = extra if name != base else plain
                pred = makers[base](seed).fit(Xs, ys).predict(X_test)
                acc = float((pred == y_test).mean())
                results[name][s].append(acc)
                print(f"{size}/class, seed {seed}, {name}: {acc:.3f}", flush=True)
                if size == SIZES[-1] and acc > best_acc:
                    best_acc, best_name, best_pred = acc, name, pred

    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, include_values=False)
    plt.title(best_name)
    plt.savefig("confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close()

    wrong = np.flatnonzero(best_pred != y_test)[:16]
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(X_test[i].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"true {y_test[i]}, said {best_pred[i]}", fontsize=8)
    fig.savefig("mistakes.png", dpi=130, bbox_inches="tight")
    plt.close()

    Xc, yc = data.balanced(X, y, 200, seed=42)
    ari = {label: float(adjusted_rand_score(yc, cluster(Xc, medoids=m)))
           for label, m in (("k-means", False), ("k-medoids", True))}

    with open("results.json", "w") as f:
        json.dump({"sizes": SIZES, "accuracy": results, "ari": ari,
                   "best": best_name}, f, indent=1)
    dashboard.build()


if __name__ == "__main__":
    main()
