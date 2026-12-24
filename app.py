"""Streamlit app — runs the RAG pipeline in-process (one process, no API server).

Two modes, and the default matters:

  * **Product docs** — retrieval over `data/product`; answers cite the passages
    they used. On a low-memory host (Streamlit Community Cloud) this switches to
    extractive mode: answers quote the leaflet instead of calling the 7B.
  * **Model only** — the 7B answers from its weights alone, no citations.
    Unavailable on low-memory hosts.

Run locally with `./run.sh up` (or `streamlit run app.py`). This root `app.py`
is also the default "Main file path" on Streamlit Community Cloud.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from backend.secrets_env import mirror as mirror_secrets

# Streamlit Cloud secrets are not environment variables; mirror the ones the
# pipeline reads (ANSWER_MODE, MODEL_ID/MODEL_FILE, HF_TOKEN, ...) before it
# imports and decides between full and extractive mode.
try:
    mirror_secrets(st.secrets)
except Exception:  # noqa: BLE001 - no secrets configured (local run)
    pass

from backend import pipeline  # noqa: E402  (must come after the secrets mirror)
from inference import LoadError  # noqa: E402

GROUNDED = "Product docs (grounded)"
UNGROUNDED = "Model only"

EXTRACTIVE = pipeline.EXTRACTIVE


@st.cache_resource(show_spinner=False)
def load_index():
    """Embedder + persisted index, loaded once per Streamlit server process."""
    return pipeline.load_rag_index()


def error_text(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return f"{exc} — run ./run.sh index to build it"
    if isinstance(exc, LoadError):
        return str(exc)
    return f"request failed: {exc}"[:400]


st.set_page_config(page_title="Medical Assistant", page_icon="🩺", layout="centered")

st.session_state.setdefault("mode", GROUNDED)
st.session_state.setdefault("grounded_history", [])
st.session_state.setdefault("chat_history", [])
if EXTRACTIVE:
    st.session_state["mode"] = GROUNDED

with st.sidebar:
    if EXTRACTIVE:
        st.caption(f"low-memory mode · extractive · {pipeline.MODEL_ID} not loaded")
        st.info(
            "This host is too small for BioMistral-7B (needs ~6.5 GB RAM), so Product "
            "docs answers quote the leaflet directly. Catalogue and availability "
            "questions work normally; Model only is unavailable. To force the model "
            "on a bigger host, set ANSWER_MODE=full (env or Streamlit secrets) — the "
            "GGUF is downloaded from Hugging Face on first use."
        )
    else:
        st.radio("Answer mode", [GROUNDED, UNGROUNDED], key="mode")
        st.caption(f"in-process pipeline · {pipeline.MODEL_ID}")

    if st.button("Check model", use_container_width=True):
        health = pipeline.health()
        st.success(
            f"mode {health.get('answer_mode')} · "
            f"model {'loaded' if health.get('loaded') else 'not loaded'} · "
            f"index {'present' if health.get('index_present') else 'MISSING'}"
        )
        st.json(health)

    if EXTRACTIVE:
        st.info(
            "Answers are verbatim quotes from the retrieved product leaflet, with the "
            "passages shown below each reply. No generated text."
        )
    elif st.session_state.mode == GROUNDED:
        st.info(
            "Answers come from the indexed product files, with the passages they "
            "used. When nothing matches, the question is answered from the model's "
            "general knowledge and marked as unverified."
        )
    else:
        st.warning(
            "No retrieval. Answers come from model weights alone — no citations, "
            "nothing to verify. Do not use this mode for product facts."
        )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.grounded_history = []
        st.session_state.chat_history = []

st.title("🩺 Medical Assistant")
if EXTRACTIVE:
    st.caption(
        "Grounded in the product index — extractive mode (low-memory host, no 7B model)."
    )
elif st.session_state.mode == GROUNDED:
    st.caption("Grounded in the product index.")
else:
    st.caption("Ungrounded: model weights only.")

# -- history ---------------------------------------------------------------
if st.session_state.mode == GROUNDED:
    for entry in st.session_state.grounded_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            if entry.get("abstained"):
                st.warning(entry.get("answer", "not covered"))
            elif entry.get("general_knowledge"):
                st.warning(
                    "General knowledge — not found in the indexed documents. "
                    "Unverified; check before use."
                )
                st.write(entry.get("answer", ""))
            else:
                st.write(entry.get("answer", ""))
            if not entry.get("general_knowledge"):
                for note in entry.get("notes") or []:
                    st.info(note)

            corrections = entry.get("corrections") or []
            if corrections:
                pairs = ", ".join(f"{c['from']} → {c['to']}" for c in corrections)
                st.caption(f"corrected product spelling: {pairs}")

            flagged = entry.get("unsupported") or []
            if flagged:
                st.warning(
                    f"{len(flagged)} sentence(s) are not supported by the retrieved "
                    "leaflet — likely the model's own knowledge. Verify before use."
                )
                with st.expander("sentences not found in the leaflet"):
                    for item in flagged:
                        st.write(f"• {item['claim']}  (support {item['support']:.2f})")

            for number, source in enumerate(entry.get("sources", []), start=1):
                title = (source.get("metadata") or {}).get("title") or "untitled"
                score = source.get("score")
                label = f"[{number}] {title}"
                if score is not None:
                    label += f" · similarity {score:.3f}"
                with st.expander(label):
                    st.write(source.get("text", ""))
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

# -- input -----------------------------------------------------------------
if prompt := st.chat_input(
    "Ask about a product…" if st.session_state.mode == GROUNDED else "Ask anything…"
):
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner(
            "quoting the leaflet…"
            if EXTRACTIVE
            else ("retrieving…" if st.session_state.mode == GROUNDED else "generating…")
        ):
            try:
                if st.session_state.mode == GROUNDED:
                    result = pipeline.answer(
                        prompt,
                        # so a follow-up like "what is the composition"
                        # still knows which product is being discussed
                        history=[
                            entry["question"]
                            for entry in st.session_state.grounded_history
                        ],
                        index=load_index(),
                    )
                    st.session_state.grounded_history.append(
                        {
                            "question": prompt,
                            "answer": result.get("answer", ""),
                            "sources": result.get("sources", []),
                            "abstained": result.get("abstained", False),
                            "unsupported": result.get("unsupported", []),
                            "corrections": result.get("corrections", []),
                            "notes": result.get("notes", []),
                            "grounded": result.get("grounded", True),
                            "general_knowledge": result.get("general_knowledge", False),
                        }
                    )
                    st.rerun()
                else:
                    reply = pipeline.chat_reply(
                        prompt, st.session_state.chat_history
                    )
                    st.session_state.chat_history.append(
                        {"role": "user", "content": prompt}
                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": reply}
                    )
                    st.rerun()
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                st.error(error_text(exc))
