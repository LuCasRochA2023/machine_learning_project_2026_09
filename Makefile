# Makefile - GNU make >= 3.81; recipes run in bash (Git Bash on Windows).
SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

.PHONY: help setup envcheck lint test data reproduce oof compare predict predict-tuned benchmark figure deliver

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | sort

setup: ## locked environment + notebook output stripping
	uv sync --all-groups --locked
	uv run nbstripout --install

envcheck: ## environment.yml must match pyproject.toml + uv.lock
	uv run python scripts/envsync.py --check

lint: envcheck ## envcheck + ruff check + ruff format --check
	uv run ruff check .
	uv run ruff format --check .

test: ## pytest
	uv run pytest

data: ## cleaning audit of data/raw -> reports/clean_audit.md
	uv run python -m project.data --data data/raw --out reports/clean_audit.md

reproduce: ## clean tree + locked env + lint + test + full run on data/sample -> reports/sample/
	@if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
	  git diff --quiet && git diff --cached --quiet || { echo "reproduce: dirty tree"; exit 1; }; \
	  test -z "$$(git ls-files -o --exclude-standard)" || { echo "reproduce: untracked"; exit 1; }; \
	fi
	uv sync --all-groups --locked
	"$(MAKE)" lint test
	mkdir -p reports/sample
	uv run python -m project.pipeline --data data/sample --out reports/sample

oof: ## out-of-fold run on data/raw -> reports/oof.md, reports/feature_importance.md
	uv run python -m project.pipeline --data data/raw --out reports

compare: ## six-algorithm comparison + grid search on data/raw -> reports/models.md, models.json
	uv run python -m project.algorithms --data data/raw --out reports

predict: ## Kaggle CSV (logistic regression, C = 1) -> reports/submissions/ + deliverables/
	uv run python -m project.predict --idea handin.yml --out deliverables

predict-tuned: ## Kaggle CSV with the tuned model in reports/models.json
	uv run python -m project.predict --idea handin.yml --out deliverables --model reports/models.json

benchmark: ## timing and memory of clean/engineer -> reports/benchmark.md
	uv run python scripts/benchmark.py --out reports/benchmark.md

figure: ## redraw reports/figures/pipeline.png
	uv run python scripts/pipeline_figure.py

deliver: ## executed notebook, standalone notebook, zip, 2-page PDF under deliverables/ (needs pandoc + LaTeX)
	uv run python scripts/deliver.py --idea handin.yml --out deliverables
