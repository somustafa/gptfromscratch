"""Part D - inference with an optional KV cache.

As a script (speed test on model M):
    python generate.py --ckpt checkpoints/M.pt --prompt "ROMEO:"
"""

import argparse
import time

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, KVCache


def _pick_next(logits, temperature, top_k, top_p, gen):
    """logits: [V] for the last position -> one token id (int)."""
    # greedy: always the arg-max token
    if temperature == 0:
        return int(torch.argmax(logits))

    logits = logits.float() / temperature

    # top-k: keep only the k largest logits
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    # top-p: keep the smallest set of most likely tokens with total probability >= p
    if top_p is not None:
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        # drop a token if the tokens BEFORE it already reach p (the first one is always kept)
        drop_sorted = (cum - sorted_probs) >= top_p
        drop = torch.zeros_like(drop_sorted)
        drop[sorted_idx] = drop_sorted
        logits = logits.masked_fill(drop, float("-inf"))

    probs = F.softmax(logits, dim=-1).cpu()
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, seed: int | None = None) -> list[int]:
    """Returns prompt_ids + the new token ids."""
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError("prompt + new tokens would exceed block_size")

    was_training = model.training
    model.eval()                                   # no dropout while generating
    device = next(model.parameters()).device

    gen = torch.Generator()                        # sampling happens on CPU -> same result on any device
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()

    ids = list(prompt_ids)
    if max_new_tokens <= 0:
        return ids

    if use_cache:
        # 1) prefill: run the whole prompt once, filling the cache
        cache = KVCache(model.config.n_layer)
        logits, _ = model(torch.tensor([ids], device=device), cache=cache)
        for step in range(max_new_tokens):
            nxt = _pick_next(logits[0, -1], temperature, top_k, top_p, gen)
            ids.append(nxt)
            if step < max_new_tokens - 1:
                # 2) after that only the NEWEST token goes through the model
                logits, _ = model(torch.tensor([[nxt]], device=device), cache=cache)
    else:
        for _ in range(max_new_tokens):
            # no cache: the whole sequence is recomputed at every step
            logits, _ = model(torch.tensor([ids], device=device))
            nxt = _pick_next(logits[0, -1], temperature, top_k, top_p, gen)
            ids.append(nxt)

    if was_training:
        model.train()
    return ids


# ------------------------------------------------------------- script part
def load_model(ckpt_path: str, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location=device)
    c = ckpt["config"]
    model = GPT(GPTConfig(
        vocab_size=1024, block_size=c["block_size"], n_layer=c["n_layer"],
        n_head=c["n_head"], n_embd=c["n_embd"], dropout=c["dropout"],
    ))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def _timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return out, time.time() - t0


def main():
    from tokenizer import BPETokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/M.pt")
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--new_tokens", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("tokenizer.json")
    model = load_model(args.ckpt, device)
    prompt = tok.encode(args.prompt)
    n = args.new_tokens
    if len(prompt) + n > model.config.block_size:
        n = model.config.block_size - len(prompt)
        print(f"note: only {n} new tokens fit in block_size")

    # 1) greedy: cache and no-cache must give identical outputs
    a = generate(model, prompt, n, temperature=0, use_cache=True)
    b = generate(model, prompt, n, temperature=0, use_cache=False)
    print("greedy identical (cache vs no cache):", a == b)

    # 2) speed: average over a few repeats (first call above also warmed up the GPU)
    t_cache = t_nocache = 0.0
    for _ in range(args.repeats):
        _, t = _timed(lambda: generate(model, prompt, n, temperature=0, use_cache=True), device)
        t_cache += t
        _, t = _timed(lambda: generate(model, prompt, n, temperature=0, use_cache=False), device)
        t_nocache += t
    tps_cache = n * args.repeats / t_cache
    tps_nocache = n * args.repeats / t_nocache
    print(f"device: {device} | new tokens: {n}")
    print(f"with cache   : {tps_cache:8.1f} tokens/s")
    print(f"without cache: {tps_nocache:8.1f} tokens/s")
    print(f"speed-up     : {tps_cache / tps_nocache:.2f}x")

    # 3) samples
    print("\n--- greedy ---")
    print(tok.decode(a))
    print("\n--- temperature 0.8, top_k 50, seed 0 ---")
    print(tok.decode(generate(model, prompt, n, temperature=0.8, top_k=50, seed=0)))
    print("\n--- temperature 1.0, top_p 0.9, seed 0 ---")
    print(tok.decode(generate(model, prompt, n, temperature=1.0, top_p=0.9, seed=0)))


if __name__ == "__main__":
    main()
