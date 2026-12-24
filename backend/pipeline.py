"""Model + index: configuration and operations for the Streamlit app.

The app calls these functions directly in-process; one module owns env loading,
the generator instance and the RAG call. On a low-memory host (e.g. Streamlit
Community Cloud) it switches to extractive answers instead of loading the 7B.
"""

from __future__ import annotations

import os
from pathlib import Path

# Keep downloaded GGUF weights inside the project when nothing else is set.
# `run.sh` exports the same value; this covers streamlit started directly.
os.environ.setdefault("HF_HOME", str(Path(".hf").resolve()))

from inference import (
    DEFAULT_FILE,
    DEFAULT_REPO,
    GenerationConfig,
    Generator,
    gpu_driver_present,
    gpu_offload_supported,
    with_system_prompt,
)
from rag import DEFAULT_EMBED_FILE, DEFAULT_EMBED_REPO, LlamaCppEmbedding, load_index
from rag.index import DEFAULT_INDEX_DIR, ask as rag_ask

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Load .env into os.environ for keys not already set by the shell."""
    path = path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


load_dotenv()

MODEL_ID = os.environ.get("MODEL_ID", DEFAULT_REPO)
INDEX_DIR = os.environ.get("INDEX_DIR", DEFAULT_INDEX_DIR)
EMBED_REPO = os.environ.get("EMBED_REPO", DEFAULT_EMBED_REPO)
EMBED_FILE = os.environ.get("EMBED_FILE", DEFAULT_EMBED_FILE)
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "3"))
RAG_MIN_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.55"))
MODEL_FILE = os.environ.get("MODEL_FILE", DEFAULT_FILE)
N_CTX = int(os.environ.get("N_CTX", "4096"))
N_THREADS = os.environ.get("N_THREADS")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))

# GPU offload: 0 = CPU only, -1 = every layer. Needs a CUDA/Metal build of
# llama-cpp-python (./run.sh setup --gpu) or the option is silently CPU.
_gpu_ok = gpu_offload_supported()


def _gpu_layers(var: str) -> int:
    """Explicit setting, or auto: all layers when the build has GPU support."""
    raw = os.environ.get(var)
    if raw is None or not raw.strip():
        return -1 if _gpu_ok else 0
    return int(raw)


N_GPU_LAYERS = _gpu_layers("N_GPU_LAYERS")
EMBED_GPU_LAYERS = _gpu_layers("EMBED_GPU_LAYERS")


# -- answering mode ----------------------------------------------------------
# BioMistral-7B Q4_K_M needs ~5 GB of RAM. Free Streamlit Community Cloud
# instances get roughly 1-3 GB and no GPU, so the 7B cannot load there. On such
# a host answers are quoted from the retrieved leaflet instead of generated
# (extractive mode); every deterministic path (catalogue, availability, guards,
# sources) still works. ANSWER_MODE=full overrides the detection, e.g. on a
# larger cloud instance.

MIN_FULL_MODEL_BYTES = 6_500_000_000
MIN_AVAILABLE_BYTES = 4_500_000_000


def _read_int(path: str) -> int | None:
    try:
        raw = Path(path).read_text().strip()
    except OSError:
        return None
    return int(raw) if raw.isdigit() else None


def _meminfo_kb(key: str) -> int | None:
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith(key + ":"):
            parts = line.split()
            return int(parts[1]) if len(parts) > 1 else None
    return None


def _memory_budget_bytes() -> int | None:
    limits = [
        _read_int("/sys/fs/cgroup/memory.max"),  # cgroup v2
        _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes"),  # cgroup v1
    ]
    limits = [v for v in limits if v and v < (1 << 60)]
    total = _meminfo_kb("MemTotal")
    if total:
        limits.append(total * 1024)
    return min(limits) if limits else None


def _low_memory_host() -> bool:
    """True when this process cannot hold BioMistral-7B comfortably."""
    if (
        os.environ.get("STREAMLIT_SHARING_MODE")
        or os.environ.get("STREAMLIT_CLOUD")
        or os.environ.get("USER") == "appuser"
    ):
        return True
    budget = _memory_budget_bytes()
    if budget is not None and budget < MIN_FULL_MODEL_BYTES:
        return True
    available = _meminfo_kb("MemAvailable")
    if available is not None and available * 1024 < MIN_AVAILABLE_BYTES:
        return True
    return False


def extractive_mode() -> bool:
    """Answer from quoted leaflet text instead of the 7B.

    ANSWER_MODE=extractive|quotes|light forces it on; ANSWER_MODE=full|model|llm
    forces the model; anything else (or unset) auto-detects.
    """
    override = os.environ.get("ANSWER_MODE", "auto").strip().lower()
    if override in {"extractive", "quotes", "light"}:
        return True
    if override in {"full", "model", "llm"}:
        return False
    return _low_memory_host()


EXTRACTIVE = extractive_mode()

generator = Generator(
    repo_id=MODEL_ID,
    filename=MODEL_FILE,
    n_ctx=N_CTX,
    n_threads=int(N_THREADS) if N_THREADS else None,
    n_gpu_layers=N_GPU_LAYERS,
)


def config() -> GenerationConfig:
    return GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE)


def index_present() -> bool:
    return (Path(INDEX_DIR) / "docstore.json").exists()


def health() -> dict:
    return {
        "ok": True,
        "mode": "generate",
        "backend": "llama.cpp",
        "model": MODEL_ID,
        "file": MODEL_FILE,
        "loaded": generator.loaded,
        "n_ctx": N_CTX,
        "n_threads": generator.n_threads,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "grounded": False,
        "index_dir": INDEX_DIR,
        "index_present": index_present(),
        "embed_model": f"{EMBED_REPO}/{EMBED_FILE}",
        "n_gpu_layers": N_GPU_LAYERS,
        "embed_gpu_layers": EMBED_GPU_LAYERS,
        "gpu_offload_supported": gpu_offload_supported(),
        "gpu_driver_present": gpu_driver_present(),
        "answer_mode": "extractive" if EXTRACTIVE else "full",
        "extractive": EXTRACTIVE,
    }


def warm() -> None:
    """Load the generator now instead of on the first question."""
    generator.load()


def load_rag_index():
    """Embedding model + persisted index. Raises FileNotFoundError if not built."""
    embedding = LlamaCppEmbedding(
        repo_id=EMBED_REPO, filename=EMBED_FILE, n_gpu_layers=EMBED_GPU_LAYERS
    )
    return load_index(INDEX_DIR, embedding)


def answer(
    question: str,
    top_k: int = 0,
    history: list[str] | None = None,
    index=None,
) -> dict:
    """Grounded answer with sources/guards. Loads the index unless one is passed.

    Raises FileNotFoundError when no index exists and LoadError when the model
    cannot load — callers decide how to surface it (HTTP 503, st.error, ...).
    """
    idx = index if index is not None else load_rag_index()
    result = rag_ask(
        idx,
        question,
        generator,
        top_k=top_k or RAG_TOP_K,
        history=list(history or []),
        min_score=RAG_MIN_SCORE,
        extractive=EXTRACTIVE,
    )
    return {
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "abstained": result["abstained"],
        "grounded": result.get("grounded", False),
        "general_knowledge": result.get("general_knowledge", False),
        # Sentences the retrieved leaflet does not support — shown, not hidden.
        "unsupported": result.get("unsupported", []),
        # Brand spellings the generator drifted on, corrected deterministically.
        "corrections": result.get("corrections", []),
        "anchors": result.get("anchors", []),
        "subject_terms": result.get("subject_terms", []),
        "ingredients": result.get("ingredients", []),
        "relationship_stated": result.get("relationship_stated", False),
        "notes": result.get("notes", []),
        "reason": result.get("reason", ""),
        "model": MODEL_ID,
        "answer_mode": "extractive" if EXTRACTIVE else "full",
    }


def chat_reply(message: str, history: list[dict] | None = None) -> str:
    """Ungrounded reply from the model weights alone (full mode only)."""
    if EXTRACTIVE:
        from inference import LoadError

        raise LoadError(
            "Model-only mode is unavailable: this low-memory deployment runs "
            "extractive Product-docs mode without BioMistral-7B."
        )
    messages = with_system_prompt(list(history or []), message)
    return generator.generate(messages, config())
