"""The 3D convolutional network used for the TCGA-KIRC experiment.

Deliberately small: three conv blocks, global average pooling, one linear
readout. The point of the experiment is what the network reads off the image,
not how well it can be made to score, so capacity is kept low and every arm gets
the same architecture, the same schedule and the same seeds.

Two initializations are averaged per arm to damp seed noise, which matters
because the cohort is small and a single init moves by several points between
seeds.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

EPOCHS, BATCH, LR, WD = 80, 16, 1e-3, 1e-4
CH, INITS = 8, 2       # channel width, and inits averaged per arm


class CNN(nn.Module):
    def __init__(self, channels: int = CH):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o),
                                 nn.ReLU(), nn.MaxPool3d(2))

        self.f = nn.Sequential(
            blk(1, channels), blk(channels, 2 * channels), blk(2 * channels, 4 * channels),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(4 * channels, 1),
        )

    def forward(self, x):
        return self.f(x).squeeze(1)


def fit(X, y, seed: int) -> CNN:
    """Train one network. Fully seeded, so the same call returns the same net."""
    torch.manual_seed(seed)
    net = CNN()
    pos = float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    X, y = torch.tensor(X)[:, None], torch.tensor(y, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(EPOCHS):
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            opt.zero_grad()
            lossf(net(X[b]), y[b]).backward()
            opt.step()
    net.eval()
    return net


def logits(net: CNN, X) -> np.ndarray:
    Xt = torch.tensor(X)[:, None]
    with torch.no_grad():
        return torch.cat([net(Xt[b]) for b in torch.arange(len(X)).split(64)]).numpy()


def fit_predict(X_train, y_train, X_test, inits: int = INITS) -> np.ndarray:
    """Train an ensemble on the training split and predict on `X_test`."""
    nets = [fit(X_train, y_train, i) for i in range(inits)]
    return (np.mean([logits(n, X_test) for n in nets], axis=0).ravel() > 0).astype(int)
