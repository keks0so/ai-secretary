#!/usr/bin/env bash
set -euo pipefail

# Build native libtinyasr shared library + download en-ru-uk.tzf & silero_vad.onnx into ./models/tinyasr
TARGET_DIR="${1:-./models/tinyasr}"
MODEL_PACK="${TINYASR_MODEL_PACK:-en-ru-uk}"
TMP_DIR="${TMPDIR:-/tmp}/tinyasr_build"

mkdir -p "${TARGET_DIR}"

if [[ ! -f "${TARGET_DIR}/${MODEL_PACK}.tzf" ]]; then
  echo "[tinyasr] Downloading ${MODEL_PACK}.tzf.gz from HuggingFace..."
  curl -fL "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/${MODEL_PACK}.tzf.gz" \
    -o "${TARGET_DIR}/${MODEL_PACK}.tzf.gz"
  gunzip -f "${TARGET_DIR}/${MODEL_PACK}.tzf.gz"
fi

if [[ ! -f "${TARGET_DIR}/silero_vad.onnx" ]]; then
  echo "[tinyasr] Downloading silero_vad.onnx.gz from HuggingFace..."
  curl -fL "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz" \
    -o "${TARGET_DIR}/silero_vad.onnx.gz"
  gunzip -f "${TARGET_DIR}/silero_vad.onnx.gz"
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: Rust toolchain (cargo) is required to build libtinyasr." >&2
  echo "Install minimal toolchain: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal" >&2
  exit 1
fi

if [[ ! -d "${TMP_DIR}/src" ]]; then
  rm -rf "${TMP_DIR}"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr.git "${TMP_DIR}"
  git -C "${TMP_DIR}" sparse-checkout set src include
fi

echo "[tinyasr] Building native shared library (c-api)..."
(cd "${TMP_DIR}" && cargo rustc --release --features c-api --crate-type cdylib)

case "$(uname -s)" in
  Darwin) LIB_NAME="libtinyasr.dylib" ;;
  Linux)  LIB_NAME="libtinyasr.so" ;;
  *)      LIB_NAME="tinyasr.dll" ;;
esac

cp "${TMP_DIR}/target/release/${LIB_NAME}" "${TARGET_DIR}/${LIB_NAME}"
echo "[tinyasr] Ready: ${TARGET_DIR}/${LIB_NAME} + ${MODEL_PACK}.tzf + silero_vad.onnx"
ls -lh "${TARGET_DIR}"
