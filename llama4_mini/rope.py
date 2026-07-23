"""Rotary positional embeddings (RoPE).

Position enters the model by rotating query/key feature pairs by a
position-dependent angle. The rotation is orthogonal, so the backward pass
is simply the rotation by the negated angle.
"""
from __future__ import annotations

import numpy as np


def build_rope(max_seq: int, head_dim: int, base: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2) / head_dim))  # (head_dim/2,)
    angles = np.outer(np.arange(max_seq), inv_freq)  # (T, head_dim/2)
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: (B, H, T, head_dim). Rotates feature pairs (x1, x2) by the angle for their position."""
    T = x.shape[2]
    c, s = cos[:T][None, None], sin[:T][None, None]  # (1,1,T,head_dim/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x2 * c + x1 * s
    return out


def rope_backward(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Transpose of the rotation = rotation by -angle."""
    return apply_rope(dy, cos, -sin)
