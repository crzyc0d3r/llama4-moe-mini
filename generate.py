"""Sample from a trained checkpoint, with temperature and top-k control.

Usage:
    python generate.py --prompt "Shall I " --temperature 0.7
    python generate.py --sweep          # same prompt at several temperatures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from llama4_mini import CharTokenizer, Llama4Mini

ROOT = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="checkpoints/model.npz")
    ap.add_argument("--prompt", type=str, default="Shall I ")
    ap.add_argument("--n-tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true",
                    help="show the effect of temperature: near-greedy to near-uniform")
    args = ap.parse_args()

    text = (ROOT / "data" / "corpus.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    model = Llama4Mini.load(str(ROOT / args.checkpoint))

    temperatures = [0.1, 0.7, 1.4] if args.sweep else [args.temperature]
    for t in temperatures:
        out = model.generate(tok.encode(args.prompt), args.n_tokens, temperature=t,
                             top_k=args.top_k, rng=np.random.default_rng(args.seed))
        print(f"--- temperature {t} ---")
        print(tok.decode(out))
        print()


if __name__ == "__main__":
    main()
