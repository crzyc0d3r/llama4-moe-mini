# llama4-moe-mini

A tiny Llama-4-style mixture-of-experts language model, pre-trained from scratch in pure NumPy — every forward **and backward** pass written by hand, no autograd, no framework.

An LLM is a learned conditional probability distribution: given the tokens so far, it scores every possible next token, and the trained weights are the parameters of that distribution. This project builds the whole pipeline at a scale you can read: character-level tokenization, multi-head self-attention with rotary positional embeddings (RoPE), sparse top-2 routing over expert MLPs plus a shared expert, RMSNorm, residual connections and causal masking, then a pre-training loop and temperature-controlled generation.

Because there is no autograd, every gradient in the repo is derived by hand — the softmax Jacobian in attention, the rotation transpose for RoPE, the renormalized top-2 gate gradients in the MoE — and all of them are verified against central finite differences in the test suite. That is the pedagogical bet of the project: you understand a transformer when you can write its backward pass.

Reference points at real scale: Meta's Llama model family ([github.com/meta-llama/llama-models](https://github.com/meta-llama/llama-models)) for the architecture pattern (RMSNorm, RoPE, gated MLPs, and in Llama 4 a shared expert beside the routed ones), and the RoPE paper ([arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)).

## What a run looks like

```
$ python train.py --steps 250
corpus: 5030 chars, vocab 42
model: 315,594 parameters (2 layers, 4 experts + 1 shared, top-2)
step     1  loss 4.2429  (12,460 tok/s)
step   250  loss 1.1137  (16,955 tok/s)
expert utilization (fraction of tokens routed to each expert):
  layer 0: [0.80, 0.41, 0.71, 0.09]
```

```
$ python generate.py --sweep --n-tokens 50
--- temperature 0.1 ---          # nearly greedy: repetitive
Shall I than thathe the thathe thathe son the the son the
--- temperature 0.7 ---          # the useful middle
Shall I on atoloror s'd son alnd nyte, / And ind; ...
--- temperature 1.4 ---          # nearly uniform: chaos
Shall I oh ,pseonti t!e tham askghyxorigate lts ...
```

That sweep is the point about sampling made concrete. If the model always picked the argmax token, output would be repetitive — so tokens are *sampled*, and temperature rescales the logits before softmax: `P_i = exp(z_i/T) / Σ exp(z_j/T)`. Low T concentrates probability on the top token; high T flattens the distribution. `temperature_demo.py` shows the same effect as pure math on one logit vector, with entropies.

## Code map

| Path | Responsibility |
|---|---|
| `llama4_mini/tokenizer.py` | character-level tokenizer (every distinct char is a token) |
| `llama4_mini/layers.py` | `Linear`, `Embedding`, `RMSNorm` — forward + hand-derived backward |
| `llama4_mini/rope.py` | rotary positional embeddings; backward = rotation by the negated angle |
| `llama4_mini/attention.py` | multi-head causal self-attention with RoPE; softmax-Jacobian backward |
| `llama4_mini/moe.py` | SwiGLU experts, linear router, top-2 renormalized gating + always-on shared expert, utilization stats |
| `llama4_mini/model.py` | pre-norm blocks with residuals, cross-entropy loss + full backward chain, temperature/top-k sampling, npz checkpointing |
| `llama4_mini/optim.py` | AdamW over `(name, value, grad)` parameter triples |
| `train.py` | pre-training loop on `data/corpus.txt` (public-domain Shakespeare sonnets) |
| `generate.py` | sampling CLI; `--sweep` shows one prompt at three temperatures |
| `temperature_demo.py` | standalone softmax-temperature math demo (no checkpoint needed) |
| `tests/test_gradcheck.py` | finite-difference verification of every backward pass; top-2 gate invariants |
| `tests/test_training.py` | a short run must actually learn; greedy decoding must be deterministic |

## Architecture

```mermaid
flowchart TB
    IDX[char ids] --> EMB[embedding]
    EMB --> B1
    subgraph B1[block x N]
        direction TB
        RN1[RMSNorm] --> ATT[multi-head causal attention<br/>RoPE on Q and K] --> R1((+ residual))
        R1 --> RN2[RMSNorm] --> MOE
        subgraph MOE[MoE feed-forward]
            RTR[linear router<br/>softmax, top-2, renormalize] --> EX[experts 1..E<br/>SwiGLU]
            SH[shared expert<br/>always on] --> SUM((weighted sum))
            EX --> SUM
        end
        MOE --> R2((+ residual))
    end
    B1 --> FN[final RMSNorm] --> HEAD[LM head] --> LOGITS[next-char logits]
    LOGITS -->|"softmax(z/T), sample"| GEN[generation]
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/ -q     # gradient checks + learning smoke test
python train.py --steps 250    # well under a minute on a laptop CPU
python generate.py --sweep     # temperature 0.1 / 0.7 / 1.4 side by side
python temperature_demo.py     # the softmax-temperature math, standalone
```

Python 3.10+, only dependency `numpy`. Checkpoints land in `checkpoints/` (gitignored). Notes: experts run densely with a top-2 mask at this scale (a production system dispatches only selected tokens and adds a load-balancing auxiliary loss — watch `expert utilization` to see why); the corpus is deliberately tiny so pre-training is minutes, not weeks.
