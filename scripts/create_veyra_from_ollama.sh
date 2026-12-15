#!/usr/bin/env bash
# Create a Veyra-branded Ollama model that starts from qwen2.5:7b weights.
# This is the Mac-usable "Veyra model" base — not a weight copy into VeyraPrime.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BASE_MODEL="${VEYRA_OLLAMA_BASE:-qwen2.5:7b}"
TARGET_NAME="${VEYRA_OLLAMA_NAME:-veyra}"
MODELFILE="${ROOT}/models/veyra.Modelfile"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Install Ollama first: https://ollama.com" >&2
  exit 1
fi

if ! curl -fsS -o /dev/null http://127.0.0.1:11434/api/tags; then
  echo "Starting ollama serve ..."
  nohup ollama serve >"${ROOT}/runs/ollama.log" 2>&1 &
  for _ in $(seq 1 40); do
    curl -fsS -o /dev/null http://127.0.0.1:11434/api/tags && break
    sleep 0.5
  done
fi

echo "Ensuring base model ${BASE_MODEL} is present ..."
ollama pull "${BASE_MODEL}"

# Allow overriding the FROM line without editing the checked-in Modelfile.
TMP_MODELFILE="$(mktemp)"
sed "s|^FROM .*|FROM ${BASE_MODEL}|" "${MODELFILE}" >"${TMP_MODELFILE}"
trap 'rm -f "${TMP_MODELFILE}"' EXIT

echo "Creating Ollama model '${TARGET_NAME}' from ${BASE_MODEL} ..."
ollama create "${TARGET_NAME}" -f "${TMP_MODELFILE}"
echo "Done. Studio can use VEYRA_OPENAI_COMPATIBLE_MODEL=${TARGET_NAME}"
ollama show "${TARGET_NAME}" | head -30
