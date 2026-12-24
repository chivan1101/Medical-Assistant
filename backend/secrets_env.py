"""Mirror Streamlit secrets into environment variables.

Streamlit Community Cloud exposes dashboard secrets through ``st.secrets``, not
``os.environ``, while the pipeline reads ``os.environ``. ``app.py`` calls
:func:`mirror` before importing the pipeline, so settings such as
``ANSWER_MODE``, ``MODEL_ID``/``MODEL_FILE`` and ``HF_TOKEN`` can be configured
from the Cloud dashboard (or a local ``.streamlit/secrets.toml``).
"""

from __future__ import annotations

import os

# Keys the pipeline reads from the environment.
PASSTHROUGH_KEYS = (
    "ANSWER_MODE",
    "MODEL_ID",
    "MODEL_FILE",
    "N_CTX",
    "N_THREADS",
    "MAX_NEW_TOKENS",
    "TEMPERATURE",
    "N_GPU_LAYERS",
    "EMBED_GPU_LAYERS",
    "EMBED_REPO",
    "EMBED_FILE",
    "RAG_TOP_K",
    "RAG_MIN_SCORE",
    "INDEX_DIR",
    "HF_TOKEN",
    "HF_HOME",
)


def mirror(secrets: object) -> list[str]:
    """Copy known keys from a mapping-like secrets object into ``os.environ``.

    Returns the keys applied. Missing/empty values are ignored; non-string
    values are coerced with ``str``. Never raises on a broken secrets object.
    """
    applied: list[str] = []
    for key in PASSTHROUGH_KEYS:
        try:
            if key not in secrets:  # type: ignore[operator]
                continue
            value = str(secrets[key]).strip()  # type: ignore[index]
        except Exception:  # noqa: BLE001 - secrets file missing or unreadable
            continue
        if value:
            os.environ[key] = value
            applied.append(key)
    return applied
