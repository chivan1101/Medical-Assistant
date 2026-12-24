"""Embeddings through llama.cpp, so RAG does not drag torch back in.

A 7B generator plus sentence-transformers would not fit this machine's RAM, and
the GGUF embedder is ~67 MB.
"""

from __future__ import annotations

import os

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field, PrivateAttr

DEFAULT_EMBED_REPO = "CompendiumLabs/bge-small-en-v1.5-gguf"
DEFAULT_EMBED_FILE = "bge-small-en-v1.5-f16.gguf"

# bge v1.5 recommends this prefix on *queries* for retrieval; documents are
# embedded bare. Asymmetric embedding is easy to get wrong and silent when wrong.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LlamaCppEmbedding(BaseEmbedding):
    repo_id: str = Field(default=DEFAULT_EMBED_REPO, description="GGUF repo")
    filename: str = Field(default=DEFAULT_EMBED_FILE, description="GGUF file")
    n_ctx: int = Field(default=512, description="token window for the embedder")
    n_threads: int = Field(
        default_factory=lambda: max(1, min(8, (os.cpu_count() or 4))),
        description="threads",
    )
    query_prefix: str = Field(default=QUERY_PREFIX, description="prepended to queries")
    # 0 = CPU only, -1 = all layers on the GPU (needs a GPU llama-cpp-python build).
    n_gpu_layers: int = Field(default=0, description="layers offloaded to the GPU")

    _model: object | None = PrivateAttr(default=None)

    def _load(self) -> object:
        if self._model is None:
            from llama_cpp import Llama

            self._model = Llama.from_pretrained(
                repo_id=self.repo_id,
                filename=self.filename,
                embedding=True,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_gpu_layers=self.n_gpu_layers,
                verbose=False,
            )
        return self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.embed(texts)  # type: ignore[attr-defined]
        return [[float(x) for x in vector] for vector in vectors]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([f"{self.query_prefix}{query}"])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)
