#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-./models/Qwen3-4B-Q4_K_M.gguf}"
HOST="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-8081}"
CTX_SIZE="${LLAMA_CTX_SIZE:-8192}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Error: GGUF model not found at ${MODEL_PATH}" >&2
  echo "Download Qwen3-4B-Q4_K_M.gguf into ./models/ first." >&2
  exit 1
fi

if ! command -v llama-server >/dev/null 2>&1; then
  echo "Error: llama-server is not installed or not in PATH." >&2
  echo "On macOS: brew install llama.cpp" >&2
  exit 1
fi

exec llama-server \
  -m "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  -ngl 99 \
  --ctx-size "${CTX_SIZE}" \
  --jinja \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --parallel 1 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
