# Open WebUI 0.14.0 with CUDA, pinned: the "cuda" tag moves. To change it, see "Update Open WebUI" in INSTALL.md.
FROM ghcr.io/open-webui/open-webui@sha256:7685b23b555bc850a4b8508debc7f58a752e9fad8336fc4439b2a0627d895c51 AS production

WORKDIR /app/monkeyNG
COPY pyproject.toml README.md LICENSE constraints.txt ./
COPY monkey_core ./monkey_core
COPY openwebui ./openwebui
COPY webapp ./webapp
COPY gateway ./gateway
COPY scripts ./scripts
COPY lexicon /app/backend/lexicon
COPY lexicon ./lexicon
COPY tests/fixtures/interviews ./examples

RUN pip install --no-cache-dir -c constraints.txt -e .

# The git commit, recorded in every report; scripts/update.py passes it in.
ARG MONKEY_CODE_VERSION=unknown
ENV MONKEY_CODE_VERSION=$MONKEY_CODE_VERSION

WORKDIR /app/backend

# Tests and development tools: docker build --target dev -t monkeyng-dev .
FROM production AS dev
WORKDIR /app/monkeyNG
COPY .importlinter ./
COPY tests ./tests
COPY docs/provenance.schema.json ./docs/
RUN pip install --no-cache-dir -c constraints.txt -e ".[dev]"
WORKDIR /app/backend
