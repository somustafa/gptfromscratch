"""Part A - Byte-level BPE tokenizer (written from scratch).

Rules implemented:
  A1  base vocabulary = 256 byte values, token id b = byte b
  A2  no pre-splitting: BPE runs over the whole byte sequence
  A3  repeat: count adjacent pairs, take the most frequent one,
      replace non-overlapping occurrences left-to-right, k-th merge -> id 256 + k
  A4  ties: smallest a, then smallest b
  A5  vocab_size = 1024 -> 768 merges
  A6  encode applies merges in the order they were learned
"""

import json

import numpy as np


def _count_pairs(ids: np.ndarray, size: int) -> np.ndarray:
    """Count every adjacent pair (a, b) in ids.

    Each pair is turned into one integer key = a * size + b, so counting
    pairs becomes counting integers (np.bincount, very fast).
    Result: counts[a * size + b] = how many times (a, b) appears.
    """
    keys = ids[:-1] * size + ids[1:]
    return np.bincount(keys, minlength=size * size)


def _merge(ids: np.ndarray, pair: tuple[int, int], new_id: int) -> np.ndarray:
    """Replace every non-overlapping occurrence of pair, scanning left to right."""
    a, b = pair
    if len(ids) < 2:
        return ids

    # all positions i where ids[i] == a and ids[i+1] == b
    pos = np.flatnonzero((ids[:-1] == a) & (ids[1:] == b))
    if len(pos) == 0:
        return ids

    # Overlap is only possible when a == b (e.g. "aaa" contains (a,a) at 0 and 1).
    # Left-to-right rule: keep a match only if it doesn't touch the previous kept one.
    if a == b:
        kept = []
        last = -2
        for p in pos.tolist():
            if p > last + 1:
                kept.append(p)
                last = p
        pos = np.array(kept, dtype=np.int64)

    out = ids.copy()
    out[pos] = new_id                      # first element of the pair becomes the new token
    return np.delete(out, pos + 1)         # second element is removed


class BPETokenizer:
    def __init__(self):
        # merges[k] = the pair that became id 256 + k
        self.merges: list[tuple[int, int]] = []
        # vocab[id] = the bytes this token stands for
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int) -> None:
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}

        for k in range(num_merges):
            if len(ids) < 2:
                break
            counts = _count_pairs(ids, vocab_size)
            # argmax returns the FIRST index with the max count.
            # Smaller key = smaller a, then smaller b  ->  this is exactly rule A4.
            best = int(np.argmax(counts))
            if counts[best] == 0:
                break
            pair = (best // vocab_size, best % vocab_size)
            new_id = 256 + k

            ids = _merge(ids, pair, new_id)
            self.merges.append(pair)
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    # ----------------------------------------------------------------- encode
    def encode(self, text: str) -> list[int]:
        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        for k, pair in enumerate(self.merges):   # A6: learned order
            if len(ids) < 2:
                break
            ids = _merge(ids, pair, 256 + k)
        return ids.tolist()

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        # errors="replace": a random id sequence may cut a multi-byte character
        return data.decode("utf-8", errors="replace")

    # -------------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        for k, (a, b) in enumerate(data["merges"]):
            tok.merges.append((a, b))
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        return tok
