"""Baseline: count-based bigram model over token ids, with add-one (Laplace) smoothing.

P(b | a) = (count(a, b) + 1) / (count(a) + V)
Validation loss = mean of -ln P(next | current) over all val pairs  (nats per token).
"""

import numpy as np

from data import append_run, get_ids, VOCAB_SIZE


def main():
    train_ids, val_ids = get_ids()
    V = VOCAB_SIZE
    train_ids = train_ids.astype(np.int64)
    val_ids = val_ids.astype(np.int64)

    # counts[a, b] = how many times token b follows token a in the training ids
    counts = np.zeros((V, V), dtype=np.float64)
    np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1)

    probs = (counts + 1) / (counts.sum(axis=1, keepdims=True) + V)   # add-one smoothing

    nll = -np.log(probs[val_ids[:-1], val_ids[1:]])
    val_loss = float(nll.mean())
    print(f"bigram validation loss: {val_loss:.4f} nats/token")

    append_run({
        "run_id": "bigram", "params": V * V, "best_val_loss": f"{val_loss:.4f}",
        "ablation": "none",
    })


if __name__ == "__main__":
    main()
