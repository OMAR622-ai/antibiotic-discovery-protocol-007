# Makefile for Antibiotic Discovery Pipeline
# Automation commands for development and deployment

.PHONY: help install install-dev test lint format clean docker-build docker-up docker-down train predict

# Default target
help:
	@echo "Antibiotic Discovery Pipeline - Available commands:"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install production dependencies"
	@echo "  make install-dev      Install development dependencies"
	@echo "  make setup            Full setup including venv creation"
	@echo ""
	@echo "Development:"
	@echo "  make test             Run tests"
	@echo "  make test-cov         Run tests with coverage"
	@echo "  make lint             Run linters"
	@echo "  make format           Format code"
	@echo "  make typecheck        Run type checking"
	@echo ""
	@echo "Training & Prediction:"
	@echo "  make download-data    Download MIBiG data"
	@echo "  make train            Train model (synthetic data)"
	@echo "  make train-mibig      Train model (MIBiG data)"
	@echo "  make predict          Run predictions"
	@echo "  make evaluate         Evaluate model"
	@echo ""
	@echo "API:"
	@echo "  make api              Start API server"
	@echo "  make api-dev          Start API server (development mode)"
	@echo ""
	@echo "UI:"
	@echo "  make ui               Start Streamlit UI"
	@echo "  make ui-dev           Start Streamlit UI (dev mode)"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     Build Docker image"
	@echo "  make docker-up        Start Docker containers"
	@echo "  make docker-down      Stop Docker containers"
	@echo "  make docker-logs      View container logs"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean            Clean build artifacts"
	@echo "  make clean-all        Clean everything including data"

# ============================================================================
# Setup
# ============================================================================

install:
	pip install -e .

install-dev:
	pip install -e ".[all]"

setup:
	python -m venv venv
	. venv/bin/activate && pip install --upgrade pip
	. venv/bin/activate && pip install -e ".[all]"
	@echo "Setup complete. Activate venv with: source venv/bin/activate"

# ============================================================================
# Development
# ============================================================================

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

lint:
	flake8 src/ scripts/ tests/
	isort --check-only src/ scripts/ tests/
	black --check src/ scripts/ tests/

format:
	isort src/ scripts/ tests/
	black src/ scripts/ tests/

typecheck:
	mypy src/

pre-commit:
	pre-commit run --all-files

# ============================================================================
# Data
# ============================================================================

download-data:
	python scripts/download_data.py --stats

generate-synthetic:
	python scripts/download_data.py --synthetic --n-samples 1000 --stats

# ============================================================================
# Training & Prediction
# ============================================================================

train:
	python scripts/train.py --synthetic --n-samples 1000

train-mibig:
	python scripts/train.py

train-tune:
	python scripts/train.py --synthetic --n-samples 1000 --tune

predict:
	python scripts/predict.py --input data/raw --output data/predictions/results.json

evaluate:
	python scripts/evaluate.py \
		--model-path data/models/best_model.pkl \
		--test-data data/models/dataset/test.parquet \
		--output-dir data/evaluation \
		--plot

# ============================================================================
# API
# ============================================================================

api:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000

api-dev:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

# ============================================================================
# UI
# ============================================================================

ui:
	streamlit run src/ui/app.py --server.port 8501

ui-dev:
	streamlit run src/ui/app.py --server.port 8501 --server.runOnSave true

# ============================================================================
# Docker
# ============================================================================

docker-build:
	docker build -f docker/Dockerfile -t antibiotic-discovery:latest .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

docker-train:
	docker-compose -f docker/docker-compose.yml --profile training up trainer

docker-shell:
	docker run -it --rm -v $(PWD)/data:/app/data antibiotic-discovery:latest bash

# ============================================================================
# Cleanup
# ============================================================================

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

clean-data:
	rm -rf data/raw/
	rm -rf data/processed/
	rm -rf data/models/
	rm -rf data/predictions/
	rm -rf data/evaluation/

clean-all: clean clean-data
	rm -rf logs/
	rm -rf venv/

# ============================================================================
# Documentation
# ============================================================================

docs:
	cd docs && make html

docs-serve:
	cd docs/_build/html && python -m http.server 8080
