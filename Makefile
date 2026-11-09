PYTHON ?= python

.PHONY: lint test smoke demo

lint:
	$(PYTHON) -m ruff check .

# -rs prints skipped tests (e.g. optional-dependency tests when optimum/onnxruntime are missing).
test:
	$(PYTHON) -m pytest -q -rs

# End-to-end pipeline on tiny synthetic data (CPU, no downloads). Needs the `ofa` extra.
smoke:
	$(PYTHON) -m pytest -q -rs tests/test_ofa_smoke.py

# Local latency-budget explorer (stdlib HTTP server, http://127.0.0.1:8000). See ofa_transformer/demo/.
demo:
	$(PYTHON) ofa_transformer/demo/app.py
