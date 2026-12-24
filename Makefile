SHELL := /bin/bash
UV ?= uv

.PHONY: help install lock test lint ui prod clean

help:
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN { FS = ":.*## " } { printf "  %-9s %s\n", $$1, $$2 }'

install: ## create .venv and install runtime + dev deps
	$(UV) sync

lock: ## resolve and write uv.lock (commit it)
	$(UV) lock

test: ## unit tests: pipeline, RAG plumbing and the Streamlit app, no model loaded
	$(UV) run pytest -q

lint: ## ruff
	$(UV) run ruff check .


ui: ## run the Streamlit UI (pipeline in-process)
	$(UV) run streamlit run app.py --server.address $${UI_HOST:-127.0.0.1} --server.port $${UI_PORT:-8501} --server.headless true

prod: ## exactly what the systemd unit runs: locked deps, no dev group
	$(UV) sync --frozen --no-dev

clean:
	rm -rf .venv .pytest_cache .ruff_cache
