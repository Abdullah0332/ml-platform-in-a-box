PYTHON ?= .venv/bin/python

.PHONY: install test lint pipeline simulate serve ui up down clean

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

pipeline:
	$(PYTHON) -m mlplatform.pipeline --model logreg
	$(PYTHON) -m mlplatform.pipeline --model gbm

simulate:
	$(PYTHON) -m mlplatform.simulate

serve:
	$(PYTHON) -m uvicorn mlplatform.serving.app:create_app --factory --port 8000

ui:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

up:
	docker compose up --build

down:
	docker compose down

clean:
	rm -rf mlflow.db mlruns mlartifacts
