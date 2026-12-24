"""Prompt assembly — no llama.cpp, no model, no network.

Mistral has no native system role, so the layout puts the system text inside the
first [INST] block. Getting this wrong degrades every answer silently, which is
why it is tested in isolation.
"""

from inference.engine import (
    SYSTEM_PROMPT,
    mistral_prompt,
    with_system_prompt,
)


def test_single_turn_uses_inst_block() -> None:
    prompt = mistral_prompt(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    )
    assert prompt == "<s>[INST] <<SYS>>\nS\n<</SYS>>\n\nU [/INST]"


def test_multi_turn_closes_assistant_and_opens_next() -> None:
    prompt = mistral_prompt(
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]
    )
    assert prompt.startswith("<s>[INST] <<SYS>>")
    assert "one [/INST] two</s>" in prompt
    assert "<s>[INST] three [/INST]" in prompt


def test_no_system_prompt_produces_plain_inst() -> None:
    prompt = mistral_prompt([{"role": "user", "content": "U"}])
    assert prompt == "<s>[INST] U [/INST]"


def test_dangling_user_turn_has_no_assistant_text() -> None:
    prompt = mistral_prompt([{"role": "user", "content": "only"}])
    assert prompt.endswith("[/INST]")
    assert "</s>" not in prompt


def test_system_prompt_is_first_for_the_api() -> None:
    messages = with_system_prompt([{"role": "user", "content": "earlier"}], "now")
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["content"] for m in messages[1:]] == ["earlier", "now"]


def test_generator_accepts_gpu_layers() -> None:
    from inference.engine import Generator

    assert Generator(n_gpu_layers=7).n_gpu_layers == 7


def test_gpu_support_probe_returns_bool() -> None:
    from inference.engine import gpu_offload_supported

    assert isinstance(gpu_offload_supported(), bool)


def test_missing_cuda_runtime_gives_a_usable_error(monkeypatch) -> None:
    """A CUDA build without libcudart must say what to run, not just fail to dlopen."""
    import sys
    import types

    import pytest

    from inference.engine import Generator, LoadError

    fake = types.ModuleType("llama_cpp")

    class _Llama:
        @staticmethod
        def from_pretrained(**_kwargs):
            raise OSError(
                "Failed to load shared library 'libllama.so': "
                "libcudart.so.12: cannot open shared object file"
            )

    fake.Llama = _Llama
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    with pytest.raises(LoadError) as caught:
        Generator().load()
    assert "CPU build" in str(caught.value)
