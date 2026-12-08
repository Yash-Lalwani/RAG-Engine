.PHONY: install infra seed serve ui test test-integration lint format

install:
	uv sync

infra:
	docker compose up -d --wait qdrant postgres

seed:
	uv run python scripts/seed_demo.py

serve:
	uv run python -m rag_engine.mcp_server

ui:
	uv run --no-project --with-requirements frontend/requirements.txt streamlit run frontend/app.py --server.address localhost

test:
	uv run pytest

test-integration:
	uv run pytest -m integration

lint:
	uv run ruff check .

format:
	uv run ruff format .
