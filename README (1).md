# GPT from Scratch

A small GPT-style language model trained on Tiny Shakespeare, with everything written from scratch in PyTorch: a byte-level BPE tokenizer, a decoder-only Transformer, a training pipeline, and KV-cache inference. Course homework (HW1).

## What is inside

| File | Purpose |
| --- | --- |
| `tokenizer.py` | Byte-level BPE tokenizer (vocab 1024, 768 merges) |
| `model.py` | Decoder-only Transformer (Pre-LN, tied embeddings, optional ablations) |
| `data.py` | Loads the text, tokenizes it once, caches the ids, writes `runs.csv` |
| `train.py` | Training loop: AdamW, warm-up + cosine schedule, gradient clipping, checkpoints, CSV logs |
| `bigram.py` | Count-based bigram baseline (add-one smoothing) |
| `generate.py` | Text generation: greedy, top-k, top-p, with or without KV cache |
| `tokenizer.json` | The trained tokenizer |
| `configs/` | One JSON config per run |
| `logs/` | One CSV log per run |
| `runs.csv` | Summary of all runs |
| `samples.txt` | Three generated samples from run L |

## Setup

```bash
pip install torch numpy pandas matplotlib
wget -nc https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

The first 90% of the text is used for training and the last 10% as the holdout shard. A GPU is recommended; a free Colab T4 is enough (every model has under 3M parameters).

## Usage

Train the tokenizer (once):

```python
from tokenizer import BPETokenizer

text = open("input.txt", encoding="utf-8").read()
train_text = text[: int(len(text) * 0.9)]

tok = BPETokenizer()
tok.train(train_text, vocab_size=1024)
tok.save("tokenizer.json")
```

Run the baseline and a training run:

```bash
python bigram.py
python train.py --config configs/M.json
```

Generate text and measure the KV-cache speed-up:

```bash
python generate.py --ckpt checkpoints/M.pt --prompt "ROMEO:"
```

Checkpoints are saved to `checkpoints/` (not included in the repository).

## Runs

Each run is defined by a JSON file in `configs/`. Losses are in nats per token on the holdout shard.

| Run | Change | Params | Best holdout loss |
| --- | --- | --- | --- |
| bigram | count-based baseline | 1,048,576 | 4.9261 |
| S | 2 layers, 2 heads, d=64 | 172,672 | 4.2655 |
| M | 4 layers, 4 heads, d=128 (reference) | 936,192 | 3.7504 |
| L | 6 layers, 6 heads, d=192 | 2,880,384 | 3.6443 |
| A1 | no position embedding | 919,808 | 3.9048 |
| A2 | Post-LN instead of Pre-LN | 936,192 | 3.8013 |
| A3 | max_lr = 1e-2 | 936,192 | 3.7709 |
| A4 | different dropout (see `configs/A4.json`) | 936,192 | 4.0211 |
| A5 | block_size = 64 | 928,000 | 3.7837 |

Inference on model M (120 new tokens, greedy): the output with and without the KV cache is identical. On the GPU the cache gives almost no speed-up (342.5 vs 340.2 tokens/s) because the model is very small.

## Architecture

- Learned token and position embeddings, added, then dropout
- Blocks: `x = x + Attn(LN1(x))`, then `x = x + MLP(LN2(x))`
- Causal self-attention with a single `Linear(d, 3d)` for Q, K, V
- MLP: `Linear(d, 4d)`, GELU (tanh approximation), `Linear(4d, d)`
- Final LayerNorm, then an output layer tied to the token embedding
- Parameter count: `V*d + T*d + L*(12*d^2 + 4*d) + 2*d`

## Notes

- Importing any module has no side effects (no training, downloading or printing).
- Some ablations (`no_pos`, `post_ln`) are selected through the `ablation` key in a config file.
