"""Local generation (llama.cpp + GGUF)."""

from .engine import (
    DEFAULT_FILE,
    DEFAULT_REPO,
    GenerationConfig,
    Generator,
    LoadError,
    ModelNotLoaded,
    gpu_driver_present,
    gpu_offload_supported,
    mistral_prompt,
    with_system_prompt,
)

__all__ = [
    "DEFAULT_FILE",
    "DEFAULT_REPO",
    "GenerationConfig",
    "Generator",
    "LoadError",
    "ModelNotLoaded",
    "gpu_driver_present",
    "gpu_offload_supported",
    "mistral_prompt",
    "with_system_prompt",
]
