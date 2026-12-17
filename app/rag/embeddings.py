"""BGE-small ONNX 向量化（CLS pooling + L2 归一化）。"""

from __future__ import annotations

from functools import lru_cache
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ..config import get_settings, resolve_path


class OnnxEmbedder:
    def __init__(self, model_path: str, tokenizer_path: str, max_len: int = 64):
        self.model_path = resolve_path(model_path)
        self.tokenizer_path = resolve_path(tokenizer_path)
        tokenizer_file = self.tokenizer_path / "tokenizer.json"
        if not self.model_path.exists():
            raise FileNotFoundError(f"embedding model not found: {self.model_path}")
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"embedding tokenizer not found: {tokenizer_file}")
        sess_opts = ort.SessionOptions()
        threads = int(os.getenv("ORT_NUM_THREADS", "0") or 0)
        if threads > 0:
            sess_opts.intra_op_num_threads = threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_length=max_len)
        self.tokenizer.enable_padding(length=max_len)
        self.max_len = max_len
        self.dim = 512

    def embed_one(self, text: str) -> np.ndarray:
        encoding = self.tokenizer.encode(text)
        output = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": np.asarray([encoding.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
            },
        )[0]
        vector = output[:, 0, :].astype(np.float32)
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        return (vector / np.maximum(norm, 1e-12))[0]

    def embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.embed_one(text) for text in texts])


@lru_cache(maxsize=1)
def get_embedder() -> OnnxEmbedder:
    settings = get_settings()
    return OnnxEmbedder(settings.embedding_onnx_path, settings.embedding_tokenizer_path)
