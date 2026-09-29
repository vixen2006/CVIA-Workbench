# syntax=docker/dockerfile:1
#
# CVIA Workbench: production image (public demo and offline workbench share this image; CVIA_MODE selects).
#
#   docker build -t cvia-workbench .
#   docker run --rm -p 8000:8000 -e PORT=8000 cvia-workbench            # public mode (default)
#   docker run --rm -p 8000:8000 -e CVIA_MODE=local -e CVIA_DATA_DIR=/data -v cvia-data:/data cvia-workbench
#
# Design notes
# * Multi-stage: the builder creates /opt/venv from requirements.lock (exact pins, wheels only, no compilers);
#   the runtime stage copies only the venv and the application files (cvia/, web/, assets/).
# * No torch in the image. The trusted PyTorch adapter is local-only; public mode never deserialises PyTorch files.
# * No network access at runtime: the app loads no CDN, font or analytics resources.
# * Non-root (uid/gid 10001). /app is root-owned and read-only to the service user. Writable state goes to
#   CVIA_DATA_DIR (default /tmp/cvia; /data is prepared for a mounted volume in local mode).
# * Everything is single-threaded (OMP/OpenBLAS threads = 1, one uvicorn worker, MALLOC_ARENA_MAX=2) to fit
#   Render free (512 MB RAM, ~0.1 CPU). onnxruntime threads are pinned to 1 in code.

ARG PYTHON_IMAGE=python:3.12-slim

# ------------------------------------------------------------------------------------------------ builder
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv

COPY requirements.lock /tmp/requirements.lock
# --only-binary: never build from source (the slim image has no compiler; every pin ships a manylinux wheel).
# pip check: fail the build if the pinned closure is inconsistent.
RUN /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.lock \
 && /opt/venv/bin/pip check \
 && /opt/venv/bin/python -c "import importlib.util as u, sys; sys.exit(1 if u.find_spec('torch') else 0)"

# ------------------------------------------------------------------------------------------------ runtime
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="CVIA Workbench" \
      org.opencontainers.image.description="Computer Vision Integrity Assurance Workbench (SIH26228)" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV CVIA_MODE=public \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    CVIA_DATA_DIR=/tmp/cvia \
    PYTHONPATH=/app \
    PATH=/opt/venv/bin:$PATH

RUN groupadd --system --gid 10001 cvia \
 && useradd --system --uid 10001 --gid 10001 --create-home --home-dir /home/cvia --shell /usr/sbin/nologin cvia \
 && mkdir -p /tmp/cvia /data \
 && chown 10001:10001 /tmp/cvia /data \
 && chmod 0700 /tmp/cvia /data

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY cvia/ /app/cvia/
COPY web/ /app/web/
# assets/ includes assets/answer_keys: the UI's clearly labelled "reveal scenario ground truth" toggle serves them
# via /api/scenario-keys. Detectors never read them (enforced by tests/test_guards.py).
COPY assets/ /app/assets/
# README.m[d]: a glob, so the build still works before README.md exists (pyproject.toml always matches).
COPY pyproject.toml README.m[d] /app/

# Pre-compile the application bytecode: at ~0.1 CPU, compiling every module on each cold start costs tens of
# seconds. PYTHONDONTWRITEBYTECODE=1 still allows reading these .pyc files.
RUN python -m compileall -q /app/cvia

USER 10001:10001

# Optional build gate: docker build --build-arg RUN_SELFCHECK=1 ... runs the installation self-check as the
# service user with a throwaway data dir (removed again, so nothing is left in the layer). Off by default.
ARG RUN_SELFCHECK=0
RUN if [ "$RUN_SELFCHECK" = "1" ]; then \
      CVIA_DATA_DIR=/tmp/cvia-selfcheck python -m cvia selfcheck && rm -rf /tmp/cvia-selfcheck; \
    fi

EXPOSE 8000

# Exec form, so no shell is needed. The port is read from $PORT (Render sets it), falling back to 8000.
# urlopen raises on non-2xx, which makes the check exit 1.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % (os.environ.get('PORT') or '8000'), timeout=4).read()"]

CMD ["sh", "-c", "exec python -m uvicorn cvia.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log --timeout-keep-alive 5"]
