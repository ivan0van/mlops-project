from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer


class Encoder:
    def __init__(self):
        folder = Path("artifacts/model")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        with safe_open(folder / "model.safetensors", framework="numpy") as weights:
            self.table = weights.get_slice("embedding.weight")[:, :256].copy()

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        vectors = []
        for item in tokens:
            if not item.ids:
                raise ValueError("empty token sequence")
            vector = self.table[item.ids].mean(axis=0)
            norm = np.linalg.norm(vector)
            if norm == 0:
                raise ValueError("zero embedding")
            vectors.append(vector / norm)
        return np.stack(vectors)
