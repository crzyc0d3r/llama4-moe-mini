"""How temperature reshapes the next-token distribution.

The model learns conditional probabilities P(next token | context). Always
picking the argmax is repetitive, so tokens are *sampled* — and temperature
rescales the logits before softmax:

    P_i = exp(z_i / T) / sum_j exp(z_j / T)

Low T concentrates mass on the most likely token (nearly greedy).
High T flattens the distribution toward uniform (highly random).
This demo needs no trained model — it is pure math on one logit vector.
"""
from __future__ import annotations

import numpy as np

TOKENS = ["the", "a", "sea", "cat", "moon"]
LOGITS = np.array([4.0, 3.2, 2.5, 1.0, 0.5])


def softmax_t(z: np.ndarray, temperature: float) -> np.ndarray:
    z = z / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def entropy(p: np.ndarray) -> float:
    return float(-np.sum(p * np.log2(p + 1e-12)))


def main() -> None:
    print(f"logits: {dict(zip(TOKENS, LOGITS.tolist()))}\n")
    header = "T      " + "".join(f"{t:>8}" for t in TOKENS) + "   entropy(bits)"
    print(header)
    print("-" * len(header))
    for T in (0.1, 0.5, 1.0, 2.0, 5.0):
        p = softmax_t(LOGITS, T)
        row = f"{T:<7}" + "".join(f"{pi:8.3f}" for pi in p) + f"   {entropy(p):.3f}"
        print(row)
    print("\nT -> 0 approaches greedy argmax; large T approaches uniform sampling.")

    rng = np.random.default_rng(0)
    print("\n20 draws at each temperature:")
    for T in (0.1, 1.0, 5.0):
        draws = [TOKENS[rng.choice(len(TOKENS), p=softmax_t(LOGITS, T))] for _ in range(20)]
        print(f"  T={T:<4} {' '.join(draws)}")


if __name__ == "__main__":
    main()
