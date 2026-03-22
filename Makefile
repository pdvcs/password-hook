PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

install:
	uv sync --extra ml

generate-data:
	$(PYTHON) -m secret_detector.data_gen --num-samples 50000

train:
	$(PYTHON) -m secret_detector.train

evaluate:
	$(PYTHON) -m secret_detector.evaluate --update-threshold

export:
	$(PYTHON) -m secret_detector.export --validate

test:
	$(PYTEST) tests/ -v --cov=secret_detector

lint:
	ruff check src/ tests/

smoke:
	$(PYTHON) -m secret_detector.data_gen --num-samples 500 --output ./data_smoke
	$(PYTHON) -m secret_detector.train --data-dir ./data_smoke --output-dir ./output_smoke --epochs 1 --batch-size 8
	$(PYTHON) -m secret_detector.evaluate --checkpoint ./output_smoke/best_model --data-dir ./data_smoke --update-threshold
	$(PYTHON) -m secret_detector.export --checkpoint ./output_smoke/best_model --validate
	$(PYTEST) tests/ -v

train-small:
	$(PYTHON) -m secret_detector.data_gen --num-samples 5000 --output ./data_small
	$(PYTHON) -m secret_detector.train --data-dir ./data_small --output-dir ./output_small --epochs 3 --batch-size 16
	$(PYTHON) -m secret_detector.evaluate --checkpoint ./output_small/best_model --data-dir ./data_small --update-threshold
	$(PYTHON) -m secret_detector.export --checkpoint ./output_small/best_model --validate

all: install generate-data train evaluate export test
