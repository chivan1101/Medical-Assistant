"""The Streamlit UI runs the pipeline in-process — no API server involved.

`streamlit.testing.v1.AppTest` executes app.py headlessly; the pipeline calls
are monkeypatched so the test needs neither the model nor the index.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

UI_APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def _full_mode(monkeypatch):
    """Tests run in full-model mode regardless of the machine's RAM."""
    from backend import pipeline

    monkeypatch.setattr(pipeline, "EXTRACTIVE", False)


def test_ui_grounded_mode_calls_the_pipeline_directly(monkeypatch) -> None:
    from backend import pipeline

    calls = {}

    def fake_answer(question, top_k=0, history=None, index=None):
        calls["question"] = question
        calls["index"] = index
        return {
            "question": question,
            "answer": "Boska is paracetamol and caffeine.",
            "sources": [],
            "abstained": False,
            "grounded": True,
            "general_knowledge": False,
            "unsupported": [],
            "corrections": [],
            "notes": [],
            "reason": "",
            "model": "fake-model",
        }

    monkeypatch.setattr(pipeline, "load_rag_index", lambda: "in-process-index")
    monkeypatch.setattr(pipeline, "answer", fake_answer)

    at = AppTest.from_file(UI_APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.chat_input[0].set_value("what is boska?").run()
    assert not at.exception
    assert calls["question"] == "what is boska?"
    assert calls["index"] == "in-process-index"
    assert any("Boska is paracetamol and caffeine." in m.value for m in at.markdown)


def test_ui_model_only_mode_calls_chat_reply(monkeypatch) -> None:
    from backend import pipeline

    monkeypatch.setattr(
        pipeline, "chat_reply", lambda message, history: f"model-only answer to {message}"
    )
    at = AppTest.from_file(UI_APP, default_timeout=60)
    at.run()
    at.radio[0].set_value("Model only").run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert any("model-only answer to hello" in m.value for m in at.markdown)


def test_ui_extractive_mode_hides_model_only_and_quotes(monkeypatch) -> None:
    from backend import pipeline

    monkeypatch.setattr(pipeline, "EXTRACTIVE", True)
    monkeypatch.setattr(pipeline, "load_rag_index", lambda: "in-process-index")

    def fake_answer(question, top_k=0, history=None, index=None):
        return {
            "question": question,
            "answer": "Boska: For pain relief.",
            "sources": [],
            "abstained": False,
            "grounded": True,
            "general_knowledge": False,
            "unsupported": [],
            "corrections": [],
            "notes": ["Extractive mode: answers quote the indexed leaflet."],
            "reason": "extractive",
            "model": "fake-model",
            "answer_mode": "extractive",
        }

    monkeypatch.setattr(pipeline, "answer", fake_answer)

    at = AppTest.from_file(UI_APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.radio) == 0, "Model only is not offered on a low-memory host"
    at.chat_input[0].set_value("what is boska used for?").run()
    assert not at.exception
    assert any("Boska: For pain relief." in m.value for m in at.markdown)
    assert any("extractive" in info.value.lower() for info in at.info)
