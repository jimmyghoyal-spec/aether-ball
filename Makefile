.DEFAULT_GOAL := help
SHELL := /bin/bash

.PHONY: help install test lint format typecheck leakage dashboard clean check

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## uv sync (creates .venv, installs runtime + dev deps)
	uv sync --all-groups

test:  ## pytest with coverage
	uv run pytest --cov --cov-report=term-missing

lint:  ## ruff check + mypy
	uv run ruff check src tests
	uv run mypy

format:  ## ruff format + import sort
	uv run ruff format src tests
	uv run ruff check --fix src tests

typecheck:  ## mypy only (strict on physics/)
	uv run mypy

leakage:  ## run only the as_of leakage suite (CLAUDE.md rule 3)
	uv run pytest tests/test_leakage.py -v

dashboard:  ## serve the local dashboard at http://127.0.0.1:8787
	uv run envbot dashboard

check: lint test  ## lint + test, the pre-commit gate

clean:  ## remove tooling caches (never touches data/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
