"""AdamW, implemented against the (name, value, grad) parameter triples."""
from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(self, params, lr: float = 3e-3, betas=(0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {name: np.zeros_like(v) for name, v, _ in params}
        self.v = {name: np.zeros_like(v) for name, v, _ in params}

    def step(self) -> None:
        self.t += 1
        for name, value, grad in self.params:
            m = self.m[name] = self.b1 * self.m[name] + (1 - self.b1) * grad
            v = self.v[name] = self.b2 * self.v[name] + (1 - self.b2) * grad * grad
            mhat = m / (1 - self.b1 ** self.t)
            vhat = v / (1 - self.b2 ** self.t)
            value -= self.lr * (mhat / (np.sqrt(vhat) + self.eps) + self.wd * value)

    def zero_grad(self) -> None:
        for _, _, grad in self.params:
            grad[...] = 0.0
