"""k-means and k-medoids."""
import numpy as np


def _sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1), 0)


def cluster(X, k=10, medoids=False, iters=50, restarts=5, seed=0):
    """Return the labels of the restart with the lowest cost."""
    rng = np.random.default_rng(seed)
    pairwise = np.sqrt(_sqdist(X, X)) if medoids else None
    best_cost, best_labels = np.inf, None
    for _ in range(restarts):
        centres = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            labels = _sqdist(X, centres).argmin(1)
            old = centres.copy()
            for c in range(k):
                members = np.flatnonzero(labels == c)
                if len(members) == 0:
                    continue
                if medoids:
                    inner = pairwise[np.ix_(members, members)].sum(1)
                    centres[c] = X[members[inner.argmin()]]
                else:
                    centres[c] = X[members].mean(0)
            if np.allclose(old, centres):
                break
        d = _sqdist(X, centres)
        labels = d.argmin(1)
        closest = d.min(1)
        cost = (np.sqrt(closest) if medoids else closest).sum()
        if cost < best_cost:
            best_cost, best_labels = cost, labels
    return best_labels
