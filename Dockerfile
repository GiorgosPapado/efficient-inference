# CPU image for running the tests and the demo. No data or weights are baked in.
#   docker build -t efficient-inference .
#   docker run --rm efficient-inference                       # make smoke + make test
#   docker run --rm -p 8000:8000 efficient-inference python ofa_transformer/demo/app.py --host 0.0.0.0
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY common common
COPY ofa_transformer ofa_transformer
COPY archive archive
COPY tests tests
COPY results results
COPY scripts scripts
COPY docs docs
COPY Makefile ./
RUN pip install --no-cache-dir -e ".[ofa,dev]" && apt-get update >/dev/null && apt-get install -y --no-install-recommends make >/dev/null && rm -rf /var/lib/apt/lists/*
EXPOSE 8000
RUN useradd -m app && chown -R app /app
USER app
CMD ["sh", "-c", "make smoke && make test"]
