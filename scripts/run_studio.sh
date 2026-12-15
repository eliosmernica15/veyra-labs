#!/usr/bin/env bash
# Supervised local Studio launcher (API :8000 + Streamlit :8501).
# Logs and PIDs are written under runs/ so the UI does not die with the shell.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p runs

export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VEYRA_BACKEND_URL="${VEYRA_BACKEND_URL:-http://127.0.0.1:8000}"
export VEYRA_API_URL="${VEYRA_API_URL:-$VEYRA_BACKEND_URL}"
export STREAMLIT_GLOBAL_DEVELOPMENT_MODE="${STREAMLIT_GLOBAL_DEVELOPMENT_MODE:-false}"

API_LOG="runs/api.log"
STUDIO_LOG="runs/studio.log"
API_PID_FILE="runs/api.pid"
STUDIO_PID_FILE="runs/studio.pid"

is_up() {
  local url="$1"
  curl -fsS -o /dev/null "$url" 2>/dev/null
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

start_api
start_studio
echo "Playground: http://127.0.0.1:8501  (left nav → Playground)"
echo "For near-frontier chat set VEYRA_OPENAI_COMPATIBLE_URL / MODEL / API_KEY (or point URL at Ollama /v1)."
