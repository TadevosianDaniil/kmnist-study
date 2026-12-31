"""A small convolutional network in PyTorch."""
import numpy as np
import torch
from torch import nn


class CNN:
    """Every run gets the same number of gradient steps, whatever the data size."""

    def __init__(self, steps=1500, batch=64, lr=1e-3, seed=0):
        self.steps, self.batch, self.lr, self.seed = steps, batch, lr, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
        images, labels = _images(X), torch.tensor(y)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        self.net.train()
        for _ in range(self.steps):
            i = torch.randint(len(images), (self.batch,))
            optimiser.zero_grad()
            loss_fn(self.net(images[i]), labels[i]).backward()
            optimiser.step()
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            return np.concatenate([self.net(b).argmax(1).numpy()
                                   for b in _images(X).split(1000)])


def _images(X):
    return torch.tensor(X, dtype=torch.float32).reshape(-1, 1, 28, 28)
