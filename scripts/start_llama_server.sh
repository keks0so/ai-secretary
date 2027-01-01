#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-./models/Qwen3-4B-Q4_K_M.gguf}"
LORA_PATH="${2:-${LLAMA_LORA_PATH:-}}"
LORA_SCALE="${LLAMA_LORA_SCALE:-1.0}"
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

EXTRA_ARGS=()
if [[ -n "${LORA_PATH}" ]]; then
  if [[ ! -f "${LORA_PATH}" ]]; then
    echo "Error: LoRA GGUF adapter not found at ${LORA_PATH}" >&2
    exit 1
  fi
  if [[ "${LORA_SCALE}" != "1.0" && "${LORA_SCALE}" != "1" ]]; then
    EXTRA_ARGS+=(--lora-scaled "${LORA_PATH}:${LORA_SCALE}")
  else
    EXTRA_ARGS+=(--lora "${LORA_PATH}")
  fi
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
  --cache-type-v q8_0 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
