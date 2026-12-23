"""Embedding models behind LangChain's `Embeddings` interface."""

import re
import zlib
from functools import cached_property
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings


class HashEmbeddings(Embeddings):
    """Hashes words and character trigrams into a vector.

    It needs no download and always gives the same result, which suits tests and CI.
    It matches spelling, not meaning, so use a real model for actual search.
    """

    def __init__(self, size: int = 512) -> None:
        self.size = size

    def embed_query(self, text: str) -> list[float]:
        vector = np.zeros(self.size)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            padded = f"#{word}#"
            for part in [word, *(padded[i : i + 3] for i in range(len(padded) - 2))]:
                bucket = zlib.crc32(part.encode())
                vector[bucket % self.size] += 1 if bucket & (1 << 31) else -1
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class LocalEmbeddings(Embeddings):
    """Runs an open-source model on the CPU with FastEmbed (ONNX). Downloads it on first use."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @cached_property
    def _model(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def create_embeddings(model_name: str) -> Embeddings:
    return HashEmbeddings() if model_name == "hash" else LocalEmbeddings(model_name)
