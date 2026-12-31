"""Kuzushiji-MNIST download, loading and balanced sampling."""
import urllib.request
from pathlib import Path

import numpy as np

URL = "http://codh.rois.ac.jp/kmnist/dataset/kmnist/"
FOLDER = Path(__file__).parent / "data"


def _array(name):
    path = FOLDER / f"{name}.npz"
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + path.name, path)
    return np.load(path)["arr_0"]


def load():
    """Return (X_train, y_train, X_test, y_test), pixels scaled to [0, 1]."""
    out = []
    for split in ("train", "test"):
        X = _array(f"kmnist-{split}-imgs")
        out += [X.reshape(len(X), -1).astype(np.float32) / 255,
                _array(f"kmnist-{split}-labels").astype(int)]
    return tuple(out)


def balanced(X, y, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False)
                          for c in np.unique(y)])
    rng.shuffle(idx)
    return X[idx], y[idx]
