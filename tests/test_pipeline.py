"""Shared pipeline module: environment detection, health and answer mapping."""

from backend import pipeline


def test_health_reports_backend_and_index_state() -> None:
    health = pipeline.health()
    assert health["ok"] is True
    assert health["backend"] == "llama.cpp"
    assert health["model"] == pipeline.MODEL_ID
    assert "index_present" in health
    assert "gpu_offload_supported" in health
    assert health["answer_mode"] in {"extractive", "full"}


def test_answer_maps_the_rag_result(monkeypatch) -> None:
    def fake_rag_ask(index, question, generator, **kwargs):
        return {"answer": "Boska is paracetamol and caffeine.", "sources": [], "abstained": False}

    monkeypatch.setattr(pipeline, "rag_ask", fake_rag_ask)
    result = pipeline.answer("what is boska?", index="fake-index")
    assert result["answer"] == "Boska is paracetamol and caffeine."
    assert result["model"] == pipeline.MODEL_ID
    assert result["grounded"] is False  # absent from the fake result -> default


def test_answer_uses_the_supplied_index_without_reloading(monkeypatch) -> None:
    def boom():
        raise AssertionError("load_rag_index should not be called when index is passed")

    monkeypatch.setattr(pipeline, "load_rag_index", boom)
    monkeypatch.setattr(
        pipeline,
        "rag_ask",
        lambda index, question, generator, **kw: {
            "answer": "ok", "sources": [], "abstained": False, "grounded": True
        },
    )
    assert pipeline.answer("q", index="cached-index")["grounded"] is True


def test_answer_mode_override(monkeypatch) -> None:
    monkeypatch.setenv("ANSWER_MODE", "extractive")
    assert pipeline.extractive_mode() is True
    monkeypatch.setenv("ANSWER_MODE", "full")
    assert pipeline.extractive_mode() is False


def test_low_memory_host_auto_selects_extractive(monkeypatch) -> None:
    monkeypatch.setenv("ANSWER_MODE", "auto")
    monkeypatch.setattr(pipeline, "_low_memory_host", lambda: True)
    assert pipeline.extractive_mode() is True
    monkeypatch.setattr(pipeline, "_low_memory_host", lambda: False)
    assert pipeline.extractive_mode() is False


def test_chat_reply_refuses_in_extractive_mode(monkeypatch) -> None:
    import pytest

    from inference import LoadError

    monkeypatch.setattr(pipeline, "EXTRACTIVE", True)
    with pytest.raises(LoadError):
        pipeline.chat_reply("hello")


def test_streamlit_secrets_are_mirrored_into_env(monkeypatch) -> None:
    from backend import secrets_env

    monkeypatch.delenv("ANSWER_MODE", raising=False)
    monkeypatch.delenv("MODEL_ID", raising=False)
    applied = secrets_env.mirror(
        {"ANSWER_MODE": "full", "MODEL_ID": "BioMistral/BioMistral-7B-GGUF", "MODEL_FILE": "ggml-model-Q2_K.gguf", "OTHER": 1}
    )
    assert applied == ["ANSWER_MODE", "MODEL_ID", "MODEL_FILE"]
    import os

    assert os.environ["ANSWER_MODE"] == "full"
    assert os.environ["MODEL_ID"] == "BioMistral/BioMistral-7B-GGUF"
    assert os.environ["MODEL_FILE"] == "ggml-model-Q2_K.gguf"
    assert "OTHER" not in os.environ
