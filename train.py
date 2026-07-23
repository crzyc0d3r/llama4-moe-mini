"""Pre-train the mini MoE transformer on the bundled corpus.

Usage:
    python train.py --steps 300
    python train.py --steps 1000 --dim 96 --n-layers 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from llama4_mini import CharTokenizer, Config, Llama4Mini
from llama4_mini.optim import AdamW

ROOT = Path(__file__).parent


def batches(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator):
    while True:
        starts = rng.integers(0, len(data) - seq - 1, size=batch)
        x = np.stack([data[s : s + seq] for s in starts])
        y = np.stack([data[s + 1 : s + seq + 1] for s in starts])
        yield x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="checkpoints/model.npz")
    args = ap.parse_args()

    text = (ROOT / "data" / "corpus.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    data = tok.encode(text)
    print(f"corpus: {len(data)} chars, vocab {tok.vocab_size}")

    cfg = Config(vocab=tok.vocab_size, dim=args.dim, n_layers=args.n_layers,
                 n_heads=args.n_heads, hidden=args.hidden, n_experts=args.n_experts,
                 max_seq=args.seq, seed=args.seed)
    model = Llama4Mini(cfg)
    n_params = sum(v.size for _, v, _ in model.params())
    print(f"model: {n_params:,} parameters "
          f"({cfg.n_layers} layers, {cfg.n_experts} experts + 1 shared, top-{cfg.top_k})")

    opt = AdamW(model.params(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    gen = batches(data, args.batch, args.seq, rng)

    t0, seen = time.time(), 0
    for step in range(1, args.steps + 1):
        x, y = next(gen)
        opt.zero_grad()
        loss = model.loss_and_backward(x, y)
        opt.step()
        seen += x.size
        if step == 1 or step % 25 == 0:
            tps = seen / (time.time() - t0)
            print(f"step {step:>5}  loss {loss:.4f}  ({tps:,.0f} tok/s)")

    print("\nexpert utilization (fraction of tokens routed to each expert):")
    for i, blk in enumerate(model.blocks):
        util = ", ".join(f"{u:.2f}" for u in blk.moe.last_utilization)
        print(f"  layer {i}: [{util}]")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print(f"\nsaved checkpoint to {out}")

    sample = model.generate(tok.encode("Shall I "), n_tokens=120, temperature=0.7,
                            rng=np.random.default_rng(1))
    print("\nsample (temperature 0.7):")
    print(tok.decode(sample))


if __name__ == "__main__":
    main()
