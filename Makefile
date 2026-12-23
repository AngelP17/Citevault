console:
	cd frontend && npm ci && npm run build

demo: console
	uv run citevault serve --demo

test:
	uv run ruff check src tests evals scripts
	uv run mypy src
	uv run pytest -q

eval:
	uv run python evals/run.py --check

bench:
	test -d tmp/bench-vault || uv run python scripts/make_bench_vault.py tmp/bench-vault --notes 2000
	uv run python scripts/bench_ask.py tmp/bench-vault

.PHONY: console demo test eval bench
