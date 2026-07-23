"""Core layers with explicit forward/backward passes (no autograd).

Every module caches what its backward pass needs during forward, exposes
its parameters as (name, value, grad) triples, and implements the exact
gradient — verified against finite differences in tests/test_gradcheck.py.
"""
from __future__ import annotations

import numpy as np


def rng_init(rng: np.random.Generator, *shape: int, scale: float | None = None) -> np.ndarray:
    scale = scale if scale is not None else 1.0 / np.sqrt(shape[0])
    return rng.normal(0.0, scale, size=shape)


def silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-x)))


def silu_grad(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 + x * (1.0 - s))


class Module:
    def params(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        return []

    def zero_grad(self) -> None:
        for _, _, g in self.params():
            g[...] = 0.0


class Linear(Module):
    def __init__(self, rng: np.random.Generator, d_in: int, d_out: int, name: str):
        self.name = name
        self.W = rng_init(rng, d_in, d_out)
        self.dW = np.zeros_like(self.W)

    def forward(self, x: np.ndarray) -> np.ndarray:  # x: (..., d_in)
        self._x = x
        return x @ self.W

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x2 = self._x.reshape(-1, self._x.shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        self.dW += x2.T @ dy2
        return dy @ self.W.T

    def params(self):
        return [(f"{self.name}.W", self.W, self.dW)]


class Embedding(Module):
    def __init__(self, rng: np.random.Generator, vocab: int, dim: int, name: str = "embed"):
        self.name = name
        self.E = rng.normal(0.0, 0.02, size=(vocab, dim))
        self.dE = np.zeros_like(self.E)

    def forward(self, idx: np.ndarray) -> np.ndarray:  # idx: (B, T) ints
        self._idx = idx
        return self.E[idx]

    def backward(self, dy: np.ndarray) -> None:
        np.add.at(self.dE, self._idx, dy)

    def params(self):
        return [(f"{self.name}.E", self.E, self.dE)]


class RMSNorm(Module):
    """y = g * x / sqrt(mean(x^2) + eps) — the normalization Llama uses."""

    def __init__(self, dim: int, name: str, eps: float = 1e-6):
        self.name = name
        self.eps = eps
        self.g = np.ones(dim)
        self.dg = np.zeros_like(self.g)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        self._r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)
        self._n = x / self._r
        return self.g * self._n

    def backward(self, dy: np.ndarray) -> np.ndarray:
        n, r = self._n, self._r
        self.dg += np.sum(dy * n, axis=tuple(range(dy.ndim - 1)))
        gdy = dy * self.g
        return (gdy - n * np.mean(gdy * n, axis=-1, keepdims=True)) / r

    def params(self):
        return [(f"{self.name}.g", self.g, self.dg)]
