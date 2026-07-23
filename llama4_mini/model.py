"""The decoder-only transformer: embeddings -> N blocks -> RMSNorm -> LM head.

Each block is pre-norm with residual connections:
    h = x + Attention(RMSNorm(x))       # RoPE inside attention
    y = h + MoE(RMSNorm(h))             # top-2 routed experts + shared expert
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .attention import CausalSelfAttention, softmax
from .layers import Embedding, Linear, Module, RMSNorm
from .moe import MoE
from .rope import build_rope


@dataclass
class Config:
    vocab: int
    dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    hidden: int = 128
    n_experts: int = 4
    top_k: int = 2
    max_seq: int = 64
    seed: int = 0


class Block(Module):
    def __init__(self, rng: np.random.Generator, cfg: Config, name: str):
        self.n1 = RMSNorm(cfg.dim, f"{name}.n1")
        self.attn = CausalSelfAttention(rng, cfg.dim, cfg.n_heads, f"{name}.attn")
        self.n2 = RMSNorm(cfg.dim, f"{name}.n2")
        self.moe = MoE(rng, cfg.dim, cfg.hidden, cfg.n_experts, cfg.top_k, f"{name}.moe")

    def forward(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        h = x + self.attn.forward(self.n1.forward(x), cos, sin)
        return h + self.moe.forward(self.n2.forward(h))

    def backward(self, dy: np.ndarray) -> np.ndarray:
        dh = dy + self.n2.backward(self.moe.backward(dy))
        return dh + self.n1.backward(self.attn.backward(dh))

    def params(self):
        return self.n1.params() + self.attn.params() + self.n2.params() + self.moe.params()


class Llama4Mini(Module):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.embed = Embedding(rng, cfg.vocab, cfg.dim)
        self.blocks = [Block(rng, cfg, f"blk{i}") for i in range(cfg.n_layers)]
        self.final = RMSNorm(cfg.dim, "final")
        self.head = Linear(rng, cfg.dim, cfg.vocab, "head")
        self.cos, self.sin = build_rope(cfg.max_seq, cfg.dim // cfg.n_heads)

    # -- forward / loss / backward ---------------------------------------
    def forward(self, idx: np.ndarray) -> np.ndarray:
        x = self.embed.forward(idx)
        for blk in self.blocks:
            x = blk.forward(x, self.cos, self.sin)
        return self.head.forward(self.final.forward(x))  # (B,T,V)

    def loss_and_backward(self, idx: np.ndarray, targets: np.ndarray) -> float:
        B, T = idx.shape
        logits = self.forward(idx)
        probs = softmax(logits)
        n = B * T
        loss = -np.mean(np.log(probs.reshape(n, -1)[np.arange(n), targets.reshape(-1)] + 1e-12))

        dlogits = probs.copy().reshape(n, -1)
        dlogits[np.arange(n), targets.reshape(-1)] -= 1.0
        dlogits = (dlogits / n).reshape(B, T, -1)

        dx = self.final.backward(self.head.backward(dlogits))
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        self.embed.backward(dx)
        return float(loss)

    def params(self):
        out = self.embed.params()
        for blk in self.blocks:
            out += blk.params()
        return out + self.final.params() + self.head.params()

    # -- sampling ---------------------------------------------------------
    def generate(self, idx: np.ndarray, n_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        out = list(idx)
        for _ in range(n_tokens):
            ctx = np.array(out[-self.cfg.max_seq:])[None, :]
            logits = self.forward(ctx)[0, -1]
            if temperature <= 1e-4:
                nxt = int(np.argmax(logits))  # greedy: always the argmax token
            else:
                z = logits / temperature  # the temperature tweak to softmax
                if top_k is not None:
                    cutoff = np.sort(z)[-top_k]
                    z = np.where(z < cutoff, -np.inf, z)
                p = softmax(z)
                nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
        return np.array(out)

    # -- checkpointing -----------------------------------------------------
    def save(self, path: str) -> None:
        arrays = {name: value for name, value, _ in self.params()}
        arrays["__config__"] = np.frombuffer(json.dumps(asdict(self.cfg)).encode(), dtype=np.uint8)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "Llama4Mini":
        data = np.load(path)
        cfg = Config(**json.loads(bytes(data["__config__"]).decode()))
        model = cls(cfg)
        for name, value, _ in model.params():
            value[...] = data[name]
        return model
