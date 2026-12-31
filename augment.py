"""Small random rotations and shifts. No flips: they would change the characters."""
import numpy as np
from scipy.ndimage import rotate, shift


def augment(X, y, copies=4, seed=0):
    rng = np.random.default_rng(seed)
    out = [X]
    for _ in range(copies):
        new = np.empty_like(X)
        for i, x in enumerate(X):
            img = rotate(x.reshape(28, 28), rng.uniform(-10, 10), reshape=False, order=1)
            new[i] = shift(img, rng.integers(-2, 3, size=2), order=1).ravel()
        out.append(np.clip(new, 0, 1))
    return np.concatenate(out), np.tile(y, copies + 1)
