"""Finite-difference verification of every hand-written backward pass.

A tiny model (RoPE attention + top-2 MoE + RMSNorm, one block) is run
through loss_and_backward, then a sample of entries from every parameter
tensor is perturbed and the analytic gradient is compared against the
central difference. float64 everywhere, so agreement should be tight.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama4_mini import Config, Llama4Mini  # noqa: E402

EPS = 1e-5
TOL = 1e-4


def build():
    cfg = Config(vocab=11, dim=8, n_layers=1, n_heads=2, hidden=12,
                 n_experts=3, top_k=2, max_seq=6, seed=3)
    model = Llama4Mini(cfg)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, cfg.vocab, size=(2, 5))
    targets = rng.integers(0, cfg.vocab, size=(2, 5))
    return model, idx, targets


def loss_only(model, idx, targets) -> float:
    from llama4_mini.attention import softmax
    logits = model.forward(idx)
    probs = softmax(logits)
    n = idx.size
    return float(-np.mean(np.log(
        probs.reshape(n, -1)[np.arange(n), targets.reshape(-1)] + 1e-12)))


def test_gradients_match_finite_differences():
    model, idx, targets = build()
    for _, _, g in model.params():
        g[...] = 0.0
    model.loss_and_backward(idx, targets)

    rng = np.random.default_rng(0)
    checked = 0
    for name, value, grad in model.params():
        flat_v = value.reshape(-1)
        flat_g = grad.reshape(-1)
        picks = rng.choice(flat_v.size, size=min(4, flat_v.size), replace=False)
        for i in picks:
            orig = flat_v[i]
            flat_v[i] = orig + EPS
            lp = loss_only(model, idx, targets)
            flat_v[i] = orig - EPS
            lm = loss_only(model, idx, targets)
            flat_v[i] = orig
            num = (lp - lm) / (2 * EPS)
            ana = flat_g[i]
            denom = max(1e-8, abs(num) + abs(ana))
            rel = abs(num - ana) / denom
            assert rel < TOL, f"{name}[{i}]: numeric {num:.3e} vs analytic {ana:.3e} (rel {rel:.2e})"
            checked += 1
    assert checked >= 80  # we really did sample broadly (4 entries x 22 tensors)


def test_moe_gates_are_top2_and_normalized():
    model, idx, targets = build()
    model.forward(idx)
    moe = model.blocks[0].moe
    gates = moe._gates
    assert np.all(np.sum(gates > 0, axis=-1) <= 2)
    np.testing.assert_allclose(np.sum(gates, axis=-1), 1.0, atol=1e-9)
