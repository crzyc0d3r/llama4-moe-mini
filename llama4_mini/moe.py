"""Mixture-of-experts feed-forward block, Llama-4 style.

A linear router scores every token against E routed experts; the top-2
gates are renormalized and mix the outputs of the selected experts. A
shared expert (always on) processes every token — the Llama 4 pattern.
Experts are SwiGLU MLPs.

At this scale, every expert runs densely on every token and the top-2 mask
zeroes the non-selected contributions. This keeps forward and backward
transparently vectorized; a production implementation dispatches only the
selected tokens to each expert (and adds a load-balancing auxiliary loss —
utilization is reported here so you can watch routing collapse or not).
"""
from __future__ import annotations

import numpy as np

from .attention import softmax
from .layers import Linear, Module, silu, silu_grad


class SwiGLU(Module):
    """y = (silu(x W1) * (x W3)) W2 — the gated MLP Llama uses."""

    def __init__(self, rng: np.random.Generator, dim: int, hidden: int, name: str):
        self.name = name
        self.w1 = Linear(rng, dim, hidden, f"{name}.w1")
        self.w3 = Linear(rng, dim, hidden, f"{name}.w3")
        self.w2 = Linear(rng, hidden, dim, f"{name}.w2")

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._h1 = self.w1.forward(x)
        self._h3 = self.w3.forward(x)
        self._a = silu(self._h1) * self._h3
        return self.w2.forward(self._a)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        da = self.w2.backward(dy)
        dh3 = da * silu(self._h1)
        dh1 = da * self._h3 * silu_grad(self._h1)
        return self.w1.backward(dh1) + self.w3.backward(dh3)

    def params(self):
        return self.w1.params() + self.w3.params() + self.w2.params()


class MoE(Module):
    def __init__(self, rng: np.random.Generator, dim: int, hidden: int,
                 n_experts: int, top_k: int, name: str):
        self.name = name
        self.E = n_experts
        self.top_k = top_k
        self.router = Linear(rng, dim, n_experts, f"{name}.router")
        self.experts = [SwiGLU(rng, dim, hidden, f"{name}.exp{e}") for e in range(n_experts)]
        self.shared = SwiGLU(rng, dim, hidden, f"{name}.shared")
        self.last_utilization: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:  # x: (B,T,D)
        B, T, D = x.shape
        xf = x.reshape(-1, D)  # (N,D)
        logits = self.router.forward(xf)  # (N,E)
        p = softmax(logits)

        top = np.argsort(-p, axis=-1)[:, : self.top_k]  # (N,k)
        mask = np.zeros_like(p)
        np.put_along_axis(mask, top, 1.0, axis=-1)
        S = np.sum(p * mask, axis=-1, keepdims=True)  # renormalizer
        gates = p * mask / S  # (N,E), zero off the top-k

        outs = np.stack([exp.forward(xf) for exp in self.experts], axis=1)  # (N,E,D)
        y = self.shared.forward(xf) + np.einsum("ne,ned->nd", gates, outs)

        self._xf, self._p, self._mask, self._S, self._gates, self._outs = xf, p, mask, S, gates, outs
        self.last_utilization = mask.mean(axis=0)  # fraction of tokens hitting each expert
        return y.reshape(B, T, D)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        B, T, D = dy.shape
        dyf = dy.reshape(-1, D)  # (N,D)
        p, mask, S, gates, outs = self._p, self._mask, self._S, self._gates, self._outs

        dx = self.shared.backward(dyf)
        for e, exp in enumerate(self.experts):
            dx += exp.backward(gates[:, e : e + 1] * dyf)

        # gate gradients: dgate_e = dy . f_e(x)
        dgates = np.einsum("nd,ned->ne", dyf, outs)  # (N,E)
        # through renormalization: gates = p*mask/S
        dp = mask * (dgates - np.sum(dgates * gates, axis=-1, keepdims=True)) / S
        # through softmax
        dlogits = p * (dp - np.sum(dp * p, axis=-1, keepdims=True))
        dx += self.router.backward(dlogits)
        return dx.reshape(B, T, D)

    def params(self):
        out = self.router.params() + self.shared.params()
        for exp in self.experts:
            out += exp.params()
        return out
