#!/usr/bin/env bash
# Supervised local Studio launcher (API :8000 + Streamlit :8501).
# Prefers loopback Ollama (4-bit instruct) when available for usable Mac chat.
# Logs and PIDs are written under runs/ so the UI does not die with the shell.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p runs

export PYTHONPATH="${ROOT}/.vendor:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VEYRA_BACKEND_URL="${VEYRA_BACKEND_URL:-http://127.0.0.1:8000}"
export VEYRA_API_URL="${VEYRA_API_URL:-$VEYRA_BACKEND_URL}"
export STREAMLIT_GLOBAL_DEVELOPMENT_MODE="${STREAMLIT_GLOBAL_DEVELOPMENT_MODE:-false}"

# Best usable local chat on Mac/Linux: Ollama 4-bit instruct (~7B fits 16GB Apple Silicon).
# Prefer a Veyra-branded Ollama model built FROM qwen2.5:7b (see scripts/create_veyra_from_ollama.sh).
OLLAMA_HOST_URL="${OLLAMA_HOST_URL:-http://127.0.0.1:11434}"
PREFERRED_OLLAMA_MODEL="${VEYRA_OPENAI_COMPATIBLE_MODEL:-veyra}"
FALLBACK_OLLAMA_MODEL="${VEYRA_OLLAMA_BASE:-qwen2.5:7b}"

API_LOG="runs/api.log"
STUDIO_LOG="runs/studio.log"
OLLAMA_LOG="runs/ollama.log"
API_PID_FILE="runs/api.pid"
STUDIO_PID_FILE="runs/studio.pid"
OLLAMA_PID_FILE="runs/ollama.pid"

is_up() {
  local url="$1"
  curl -fsS -o /dev/null "$url" 2>/dev/null
}

start_ollama() {
  if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama not installed — Studio will use the local Veyra research checkpoint."
    echo "Install from https://ollama.com for usable Mac chat (qwen2.5:7b / llama3.1:8b)."
    return
  fi
  if ! is_up "${OLLAMA_HOST_URL}/api/tags"; then
    echo "Starting Ollama on :11434 ..."
    nohup ollama serve >"$OLLAMA_LOG" 2>&1 &
    echo $! >"$OLLAMA_PID_FILE"
    for _ in $(seq 1 40); do
      if is_up "${OLLAMA_HOST_URL}/api/tags"; then
        break
      fi
      sleep 0.5
    done
  fi
  if ! is_up "${OLLAMA_HOST_URL}/api/tags"; then
    echo "Ollama did not become healthy. See $OLLAMA_LOG" >&2
    return
  fi
  _ollama_has() {
    ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$1\|$1:latest"
  }
  # Prefer Veyra-from-Qwen; build it once if only the base model exists.
  if ! _ollama_has "${PREFERRED_OLLAMA_MODEL}"; then
    if [[ "${PREFERRED_OLLAMA_MODEL}" == "veyra" ]]; then
      if ! _ollama_has "${FALLBACK_OLLAMA_MODEL}"; then
        echo "Pulling ${FALLBACK_OLLAMA_MODEL} (base weights for Veyra) ..."
        ollama pull "${FALLBACK_OLLAMA_MODEL}" || true
      fi
      if _ollama_has "${FALLBACK_OLLAMA_MODEL}"; then
        echo "Creating Veyra Ollama model from ${FALLBACK_OLLAMA_MODEL} ..."
        bash "${ROOT}/scripts/create_veyra_from_ollama.sh" || true
      fi
    fi
    if ! _ollama_has "${PREFERRED_OLLAMA_MODEL}"; then
      echo "Falling back to ${FALLBACK_OLLAMA_MODEL} ..."
      PREFERRED_OLLAMA_MODEL="${FALLBACK_OLLAMA_MODEL}"
      if ! _ollama_has "${PREFERRED_OLLAMA_MODEL}"; then
        ollama pull "${PREFERRED_OLLAMA_MODEL}" || echo "Model pull skipped/failed; API will auto-pick any installed Ollama model."
      fi
    fi
  fi
  # Explicit env so Playground defaults to the quantized backend even before autodiscover.
  if [[ -z "${VEYRA_OPENAI_COMPATIBLE_URL:-}" ]]; then
    export VEYRA_OPENAI_COMPATIBLE_URL="${OLLAMA_HOST_URL}/v1"
    export VEYRA_OPENAI_COMPATIBLE_MODEL="${PREFERRED_OLLAMA_MODEL}"
    export VEYRA_OPENAI_COMPATIBLE_ID="${VEYRA_OPENAI_COMPATIBLE_ID:-ollama-local}"
    export VEYRA_OPENAI_COMPATIBLE_API_KEY="${VEYRA_OPENAI_COMPATIBLE_API_KEY:-ollama}"
  fi
  echo "Ollama ready — Playground will use ${VEYRA_OPENAI_COMPATIBLE_MODEL}"
}

start_api() {
  if is_up "http://127.0.0.1:8000/api/health"; then
    echo "API already healthy on :8000"
    return
  fi
  echo "Starting API on :8000 ..."
  nohup python3 -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000 \
    >"$API_LOG" 2>&1 &
  echo $! >"$API_PID_FILE"
  for _ in $(seq 1 30); do
    if is_up "http://127.0.0.1:8000/api/health"; then
      echo "API ready"
      return
    fi
    sleep 0.5
  done
  echo "API failed to become healthy. See $API_LOG" >&2
  exit 1
}

start_studio() {
  if is_up "http://127.0.0.1:8501/"; then
    echo "Studio already healthy on :8501"
    return
  fi
  echo "Starting Streamlit Studio on :8501 ..."
  nohup python3 -m streamlit run apps/studio/app.py \
    >"$STUDIO_LOG" 2>&1 &
  echo $! >"$STUDIO_PID_FILE"
  for _ in $(seq 1 40); do
    if is_up "http://127.0.0.1:8501/"; then
      echo "Studio ready at http://127.0.0.1:8501"
      return
    fi
    sleep 0.5
  done
  echo "Studio failed to become healthy. See $STUDIO_LOG" >&2
  exit 1
}

start_ollama
start_api
start_studio
echo "Playground: http://127.0.0.1:8501  (left nav → Playground)"
echo "Best local chat: Ollama ${VEYRA_OPENAI_COMPATIBLE_MODEL:-<none>} via ${VEYRA_OPENAI_COMPATIBLE_URL:-autodiscover}."
echo "Hosted frontier: set VEYRA_OPENAI_COMPATIBLE_URL / MODEL / API_KEY in App Secrets."
