"""A short training run must actually learn (loss drops substantially)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from llama4_mini import CharTokenizer, Config, Llama4Mini  # noqa: E402
from llama4_mini.optim import AdamW  # noqa: E402


def test_loss_decreases():
    text = (Path(__file__).parent.parent / "data" / "corpus.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = tok.encode(text)

    cfg = Config(vocab=tok.vocab_size, dim=32, n_layers=1, n_heads=2, hidden=48,
                 n_experts=3, top_k=2, max_seq=32, seed=0)
    model = Llama4Mini(cfg)
    opt = AdamW(model.params(), lr=3e-3)
    rng = np.random.default_rng(0)

    losses = []
    for _ in range(120):
        starts = rng.integers(0, len(data) - cfg.max_seq - 1, size=8)
        x = np.stack([data[s : s + cfg.max_seq] for s in starts])
        y = np.stack([data[s + 1 : s + cfg.max_seq + 1] for s in starts])
        opt.zero_grad()
        losses.append(model.loss_and_backward(x, y))
        opt.step()

    first, last = np.mean(losses[:10]), np.mean(losses[-10:])
    assert last < first * 0.75, f"loss did not drop enough: {first:.3f} -> {last:.3f}"


def test_generate_shapes_and_determinism_at_zero_temperature():
    text = "abcabcabc"
    tok = CharTokenizer(text)
    cfg = Config(vocab=tok.vocab_size, dim=16, n_layers=1, n_heads=2, hidden=24,
                 n_experts=2, top_k=1, max_seq=8, seed=0)
    model = Llama4Mini(cfg)
    a = model.generate(tok.encode("ab"), 10, temperature=0.0)
    b = model.generate(tok.encode("ab"), 10, temperature=0.0)
    assert np.array_equal(a, b)  # greedy decoding is deterministic
    assert len(a) == 12
