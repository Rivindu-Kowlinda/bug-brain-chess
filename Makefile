.PHONY: setup data verify dev test lint build

setup:
	bash scripts/setup.sh

data:
	.venv/bin/python scripts/acquire_malecns.py
	.venv/bin/python scripts/prepare_malecns.py

verify:
	.venv/bin/python scripts/acquire_malecns.py --verify-only

dev:
	npm run dev

test:
	.venv/bin/pytest
	npm --prefix frontend test -- --run

lint:
	.venv/bin/ruff check .

build:
	npm --prefix frontend run build
