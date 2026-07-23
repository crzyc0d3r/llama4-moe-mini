"""Multi-head causal self-attention with rotary positional embeddings."""
from __future__ import annotations

import numpy as np

from .layers import Linear, Module
from .rope import apply_rope, rope_backward


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class CausalSelfAttention(Module):
    def __init__(self, rng: np.random.Generator, dim: int, n_heads: int, name: str):
        assert dim % n_heads == 0
        self.name = name
        self.H = n_heads
        self.hd = dim // n_heads
        self.wq = Linear(rng, dim, dim, f"{name}.wq")
        self.wk = Linear(rng, dim, dim, f"{name}.wk")
        self.wv = Linear(rng, dim, dim, f"{name}.wv")
        self.wo = Linear(rng, dim, dim, f"{name}.wo")

    def _split(self, x: np.ndarray) -> np.ndarray:  # (B,T,D) -> (B,H,T,hd)
        B, T, D = x.shape
        return x.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)

    def _merge(self, x: np.ndarray) -> np.ndarray:  # (B,H,T,hd) -> (B,T,D)
        B, H, T, hd = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H * hd)

    def forward(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        B, T, D = x.shape
        self._cos, self._sin = cos, sin
        q = self._split(self.wq.forward(x))
        k = self._split(self.wk.forward(x))
        v = self._split(self.wv.forward(x))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.hd)  # (B,H,T,T)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # causal: no peeking ahead
        scores = np.where(mask[None, None], -1e30, scores)
        p = softmax(scores)

        out = p @ v  # (B,H,T,hd)
        self._q, self._k, self._v, self._p = q, k, v, p
        return self.wo.forward(self._merge(out))

    def backward(self, dy: np.ndarray) -> np.ndarray:
        q, k, v, p = self._q, self._k, self._v, self._p
        d_out = self._split(self.wo.backward(dy))  # (B,H,T,hd)

        dp = d_out @ v.transpose(0, 1, 3, 2)  # (B,H,T,T)
        dv = p.transpose(0, 1, 3, 2) @ d_out
        dscores = p * (dp - np.sum(dp * p, axis=-1, keepdims=True))  # softmax jacobian
        dscores /= np.sqrt(self.hd)

        dq = dscores @ k
        dk = dscores.transpose(0, 1, 3, 2) @ q
        dq = rope_backward(dq, self._cos, self._sin)
        dk = rope_backward(dk, self._cos, self._sin)

        dx = self.wq.backward(self._merge(dq))
        dx += self.wk.backward(self._merge(dk))
        dx += self.wv.backward(self._merge(dv))
        return dx

    def params(self):
        return self.wq.params() + self.wk.params() + self.wv.params() + self.wo.params()
