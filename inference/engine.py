"""Local generation with llama.cpp over a GGUF file.

Why not transformers: BioMistral-7B is ~14.5 GB in fp16 and this machine has far
less free RAM. A Q4_K_M GGUF is ~4.4 GB and runs from RAM through mmap, so the
backend is llama.cpp rather than torch.

`llama_cpp` is imported inside `load()` so this module imports instantly, the app
can report its status before a model exists, and the tests never need the binding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = "BioMistral/BioMistral-7B-GGUF"
DEFAULT_FILE = "ggml-model-Q4_K_M.gguf"

SYSTEM_PROMPT = (
    "You are a clinical reference assistant used by qualified clinicians. "
    "Answer concisely, name your uncertainty, and say when a question is outside "
    "your knowledge. Do not invent doses, thresholds or citations."
)


class LoadError(RuntimeError):
    """The model could not be loaded."""


class ModelNotLoaded(LoadError):
    """The binding is missing, or the process has not loaded the model yet."""


def gpu_driver_present() -> bool:
    """Is the NVIDIA kernel driver loaded? (A CUDA build cannot work without it.)"""
    import shutil

    return Path("/proc/driver/nvidia/version").exists() or bool(shutil.which("nvidia-smi"))


def gpu_offload_supported() -> bool:
    """Does this llama-cpp-python build have GPU offload compiled in?

    False on a CPU wheel even when a GPU is present — the flag exists, the code
    behind it does not. Used by pipeline.health() and ./run.sh check.
    """
    try:
        import llama_cpp

        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:  # noqa: BLE001 - not installed, or an old binding
        return False


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 512
    # 0.0 = greedy: reproducible, and the safer default for clinical text.
    temperature: float = 0.0
    top_p: float = 0.9
    # Greedy decoding loops on small models — the same sentence until the token
    # budget runs out. A mild penalty breaks the cycle without changing facts.
    # 1.0 disables it.
    repeat_penalty: float = 1.15


def with_system_prompt(history: list[dict], message: str) -> list[dict]:
    """System prompt first, then prior turns, then the new message."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})
    return messages


def mistral_prompt(messages: list[dict]) -> str:
    """Mistral-instruct layout, for GGUFs that ship no chat template.

    Mistral has no native system role, so the system text goes inside the first
    `[INST]` block, as the model's own template does.
    """
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    turns: list[tuple[str, str | None]] = []
    pending = ""
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        if role == "user":
            pending = message["content"]
        elif role == "assistant":
            turns.append((pending, message["content"]))
            pending = ""
    if pending:
        turns.append((pending, None))

    parts: list[str] = []
    for index, (user, assistant) in enumerate(turns):
        prefix = f"<<SYS>>\n{system}\n<</SYS>>\n\n" if index == 0 and system else ""
        block = f"<s>[INST] {prefix}{user} [/INST]"
        if assistant:
            block += f" {assistant}</s>"
        parts.append(block)
    return "".join(parts)


class Generator:
    def __init__(
        self,
        repo_id: str = DEFAULT_REPO,
        filename: str = DEFAULT_FILE,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        n_batch: int = 512,
        n_gpu_layers: int = 0,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.n_ctx = n_ctx
        self.n_threads = n_threads or max(1, min(16, (os.cpu_count() or 4)))
        self.n_batch = n_batch
        # 0 = CPU only, -1 = offload every layer to the GPU. Needs a GPU build
        # of llama-cpp-python (./run.sh setup --gpu).
        self.n_gpu_layers = n_gpu_layers
        self._llm: object | None = None
        self._chat_template = True

    @property
    def loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        if self.loaded:
            return
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - dependency failure
            raise ModelNotLoaded(
                "llama-cpp-python is not installed — run ./run.sh setup"
            ) from exc

        print(
            f"[model] loading {self.repo_id}/{self.filename} "
            f"(n_ctx={self.n_ctx}, n_gpu_layers={self.n_gpu_layers}, "
            f"n_threads={self.n_threads})",
            flush=True,
        )
        try:
            self._llm = Llama.from_pretrained(
                repo_id=self.repo_id,
                filename=self.filename,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_batch=self.n_batch,
                n_gpu_layers=self.n_gpu_layers,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - network, disk or format failure
            text = str(exc)
            if "libcudart" in text or "libcublas" in text:
                raise LoadError(
                    "CUDA runtime libraries are missing (libcudart/libcublas) — "
                    "./run.sh setup restores the CPU build; ./run.sh setup --gpu "
                    "installs the CUDA wheel plus runtime libs (NVIDIA driver required)"
                ) from exc
            if "libcuda.so" in text:
                raise LoadError(
                    "the NVIDIA driver is not loaded (libcuda.so.1 missing) — install "
                    "it, then ./run.sh setup --gpu; or ./run.sh setup for the CPU build"
                ) from exc
            raise LoadError(
                f"could not load {self.repo_id}/{self.filename}: {text}"[:400]
            ) from exc

    def generate(self, messages: list[dict], config: GenerationConfig) -> str:
        self.load()
        llm = self._llm

        if self._chat_template:
            try:
                result = llm.create_chat_completion(  # type: ignore[attr-defined]
                    messages=messages,
                    max_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    repeat_penalty=config.repeat_penalty,
                )
                return str(result["choices"][0]["message"]["content"]).strip()
            except Exception as exc:  # noqa: BLE001 - usually "no chat template"
                if "chat template" not in str(exc).lower():
                    raise
                # Fall back to our own Mistral layout for the rest of the session.
                self._chat_template = False

        result = llm(  # type: ignore[operator]
            mistral_prompt(messages),
            max_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            repeat_penalty=config.repeat_penalty,
            stop=["</s>", "[INST]"],
        )
        return str(result["choices"][0]["text"]).strip()
