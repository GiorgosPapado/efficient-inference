PYTHON ?= python

.PHONY: lint test

lint:
	$(PYTHON) -m ruff check .

# -rs prints skipped tests (e.g. optional-dependency tests when optimum/onnxruntime are missing).
test:
	$(PYTHON) -m pytest -q -rs
