"""Retrieval-augmented answering over a product corpus (LlamaIndex + llama.cpp)."""

from .embeddings import DEFAULT_EMBED_FILE, DEFAULT_EMBED_REPO, LlamaCppEmbedding
from .verify import (
    DEFAULT_MIN_OVERLAP,
    correct_product_names,
    unsupported_claims,
)
from .index import (
    DEFAULT_INDEX_DIR,
    ask,
    build_index,
    build_messages,
    documents_from_dir,
    load_index,
)

__all__ = [
    "DEFAULT_EMBED_FILE",
    "DEFAULT_EMBED_REPO",
    "DEFAULT_INDEX_DIR",
    "LlamaCppEmbedding",
    "ask",
    "build_index",
    "build_messages",
    "documents_from_dir",
    "load_index",
    "DEFAULT_MIN_OVERLAP",
    "correct_product_names",
    "unsupported_claims",
]
