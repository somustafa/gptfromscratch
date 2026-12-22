"""Part B - decoder-only Transformer (GPT), written from scratch.

Architecture (from the spec):
  embeddings : token (V x d) + position (T x d), added, then dropout
  block (xL) : x = x + Attn(LN1(x)) ; x = x + MLP(LN2(x))      (Pre-LN)
  attention  : Linear(d, 3d) -> Q, K, V -> H heads -> QK^T / sqrt(d/H)
               -> causal mask -> softmax -> dropout -> @V -> merge -> Linear(d, d)
  MLP        : Linear(d, 4d) -> GELU(tanh) -> Linear(4d, d) -> dropout
  output     : final LayerNorm -> Linear(d, V), weight tied to token embedding
  init       : Linear / Embedding ~ N(0, 0.02), LayerNorm weight 1, bias 0
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class KVCache:
    """Stores keys and values of all earlier positions, one {"k", "v"} dict per layer.
    k, v have shape [B, H, S, head_dim], where S = number of positions seen so far (= pos)."""

    def __init__(self, n_layer: int):
        self.layers = [{"k": None, "v": None} for _ in range(n_layer)]
        self.pos = 0


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)

        # Lower-triangular matrix: mask[i, j] = 1 if j <= i (position i may look at j).
        # A buffer, not a parameter: it moves with .to(device) but is never trained.
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x, layer_cache=None, start=0):
        """layer_cache: None (normal training) or a dict {"k": ..., "v": ...} for this layer.
        start: position of the first token of x in the whole sequence (0 without a cache)."""
        B, T, C = x.shape                       # batch, time (sequence length), channels (d)

        q, k, v = self.qkv(x).split(C, dim=2)   # each [B, T, C]

        # split C into H heads of size C/H, and put the head dim before time:
        # [B, T, C] -> [B, T, H, hd] -> [B, H, T, hd]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # KV cache: glue the stored keys/values of earlier positions in front of the new ones,
        # then store the result so the next step can reuse it
        if layer_cache is not None:
            if layer_cache["k"] is not None:
                k = torch.cat([layer_cache["k"], k], dim=2)
                v = torch.cat([layer_cache["v"], v], dim=2)
            layer_cache["k"], layer_cache["v"] = k, v
        S = k.size(2)                           # number of keys (= T without a cache)

        # scores [B, H, T, S]: how much query position i attends to key position j
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # causal mask: future positions get -inf, so softmax gives them weight 0.
        # queries are positions start..start+T-1, keys are positions 0..S-1
        scores = scores.masked_fill(self.mask[:, :, start:start + T, :S] == 0, float("-inf"))

        att = F.softmax(scores, dim=-1)
        att = self.attn_drop(att)

        y = att @ v                             # [B, H, T, hd]
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # merge heads back -> [B, T, C]
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.out = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.fc(x)
        x = F.gelu(x, approximate="tanh")
        x = self.out(x)
        return self.drop(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, layer_cache=None, start=0):
        x = x + self.attn(self.ln1(x), layer_cache, start)   # Pre-LN + residual
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        # weight tying: the output layer uses the SAME tensor as the token embedding
        # (both are shaped [V, d]), so it is one parameter, not two
        self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, cache=None):
        """cache (optional, Part D): a KVCache. Without it this is the plain Part B forward."""
        B, T = idx.shape
        start = cache.pos if cache is not None else 0         # tokens already in the cache
        assert start + T <= self.config.block_size, f"sequence length {start + T} > block_size"

        pos = torch.arange(start, start + T, device=idx.device)   # [T]
        x = self.tok_emb(idx) + self.pos_emb(pos)             # [B, T, d] + [T, d]
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            layer_cache = cache.layers[i] if cache is not None else None
            x = block(x, layer_cache, start)
        if cache is not None:
            cache.pos += T

        x = self.ln_f(x)
        logits = self.lm_head(x)                              # [B, T, V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(B * T, -1), targets.view(B * T)   # mean over all positions
            )
        return logits, loss

    def num_params(self) -> int:
        # .parameters() already yields a shared (tied) tensor only once
        return sum(p.numel() for p in self.parameters())
