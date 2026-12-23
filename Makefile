console:
	cd frontend && npm ci && npm run build

demo: console
	uv run citevault serve --demo

test:
	uv run ruff check src tests evals
	uv run mypy src
	uv run pytest -q

eval:
	uv run python evals/run.py --check

.PHONY: console demo test eval
