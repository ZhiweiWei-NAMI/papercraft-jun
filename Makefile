SHELL := /bin/bash
unexport BASH_ENV
NODE_BIN ?= $(shell dirname $$(command -v node 2>/dev/null || echo /usr/bin/node))
export PATH := $(NODE_BIN):$(CURDIR)/.venv/bin:$(PATH)
export PYTHONPATH := $(CURDIR)
PYTHON := $(CURDIR)/.venv/bin/python
ENV_FILE_FLAG := $(if $(wildcard $(CURDIR)/.env),--env-file $(CURDIR)/.env,)

.PHONY: help install install-gpu gen-types mock-bundle fixtures dev test test-cv test-e2e download-models

help:
	@echo "Targets: install | install-gpu | dev | test | test-cv | test-e2e | gen-types | mock-bundle | fixtures | download-models"

install:
	bash $(CURDIR)/install.sh

install-gpu:
	bash $(CURDIR)/install.sh --gpu

gen-types:
	$(PYTHON) scripts/export_openapi.py backend/openapi.json
	cd frontend && npx openapi-typescript ../backend/openapi.json -o src/api/schema.d.ts
	cd frontend && npx tsc -p tsconfig.app.json --noEmit

mock-bundle:
	$(PYTHON) scripts/gen_mock_bundle.py

fixtures:
	$(PYTHON) scripts/gen_synthetic_fixtures.py

dev:
	@echo "Starting PaperCraft Diorama backend + frontend..."
	@trap 'kill 0' EXIT; \
	$(PYTHON) -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload $(ENV_FILE_FLAG) & \
	cd frontend && npm run dev -- --host 0.0.0.0 --port 5173

test:
	$(PYTHON) -m pytest tests/ -k "not live_magpie" -q

test-cv:
	$(PYTHON) -m pytest tests/test_cv_pipeline.py -v

test-e2e:
	cd frontend && npx playwright test

download-models:
	$(PYTHON) scripts/download_models.py
