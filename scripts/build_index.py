"""Build the product index. Needs only the ~67 MB embedder, not the 7B model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Same project-local cache as the API, so indexing and serving share one copy.
os.environ.setdefault("HF_HOME", str(Path(".hf").resolve()))

from rag import LlamaCppEmbedding, build_index  # noqa: E402
from rag.index import documents_from_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="data/product", help="corpus directory")
    parser.add_argument("--out", default="data/index", help="index directory")
    args = parser.parse_args()

    documents = documents_from_dir(args.docs)
    print(f"read {len(documents)} file(s) from {args.docs}")

    embedding = LlamaCppEmbedding()
    index = build_index(documents, embedding, args.out)
    nodes = len(index.docstore.docs)
    print(f"wrote index to {args.out} ({nodes} nodes)")


if __name__ == "__main__":
    main()
