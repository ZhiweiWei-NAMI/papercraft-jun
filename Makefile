SHELL := /bin/bash
NODE_BIN ?= $(shell dirname $$(command -v node 2>/dev/null || echo /usr/bin/node))
PATH := $(NODE_BIN):$(CURDIR)/.venv/bin:$(PATH)
PYTHON := $(CURDIR)/.venv/bin/python

.PHONY: help gen-types mock-bundle fixtures dev test-cv test-e2e download-models

help:
	@echo "Targets: gen-types | mock-bundle | fixtures | dev | test-cv | test-e2e | download-models"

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
	$(PYTHON) -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload & \
	cd frontend && npm run dev -- --host 0.0.0.0 --port 5173

test-cv:
	$(PYTHON) -m pytest tests/test_cv_pipeline.py -v

test-e2e:
	cd frontend && npx playwright test

download-models:
	$(PYTHON) scripts/download_models.py
