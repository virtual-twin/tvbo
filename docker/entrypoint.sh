#!/bin/bash
set -e

# Without an NVIDIA card the version check of JAX's CUDA plugin ends in a long error on every start, before JAX falls back to the CPU; /dev/dxg is the card under Windows.
if [ ! -e /dev/nvidiactl ] && [ ! -e /dev/dxg ]; then
    export JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
fi

# An explicit command (the docs render, `tvbo run --container`) runs verbatim; falling through would start uvicorn on the mounted checkout, which lacks the generated datamodel.
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

MODE=${MODE:-api}
echo "Starting TVBO container in $MODE mode..."

# Install from mounted source if available (dev mode)
if [ -f /app/pyproject.toml ]; then
    echo "Installing tvbo from mounted dev source..."
    pip install -e /app 2>&1 | tail -5
fi

case "$MODE" in
    api)
        echo "Launching API server on port 8000..."
        # --reload (file watcher + reloader subprocess) only when DEV=1; the shipped image runs one process.
        RELOAD=""
        [ "${DEV:-0}" = "1" ] && RELOAD="--reload"
        exec uvicorn tvbo.api.main:app --host 0.0.0.0 --port 8000 ${RELOAD}
        ;;
    jupyter)
        echo "Launching Jupyter Lab on port 8888..."
        exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=''
        ;;
    *)
        echo "ERROR: Mode '$MODE' not recognized. Use MODE=api or MODE=jupyter"
        exit 1
        ;;
esac
