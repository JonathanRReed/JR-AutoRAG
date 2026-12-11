#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_DIR="${ROOT_DIR}/api"
VENV_PATH="${VENV_PATH:-${ROOT_DIR}/.venv}"
API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${PORT:-3000}"

API_RUNNER=()
if [[ -x "${API_DIR}/.venv/bin/python" ]]; then
  API_RUNNER=("${API_DIR}/.venv/bin/python" -m)
elif command -v uv >/dev/null 2>&1; then
  API_RUNNER=(uv run --project "${API_DIR}" python -m)
elif [[ -x "${VENV_PATH}/bin/python" ]]; then
  API_RUNNER=("${VENV_PATH}/bin/python" -m)
elif command -v python3 >/dev/null 2>&1; then
  API_RUNNER=("$(command -v python3)" -m)
else
  printf 'Python 3 or uv is required to start the API.\n' >&2
  exit 1
fi

SELF_PGID="$(ps -o pgid= -p "$$" 2>/dev/null | tr -d ' ' || true)"
CLEANED_UP=0
API_PID=""
WEB_PID=""

spawn_in_group() {
  if command -v setsid >/dev/null 2>&1; then
    exec setsid "$@"
  elif command -v python3 >/dev/null 2>&1; then
    exec python3 -c 'import os, sys; os.setpgrp(); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
  else
    exec "$@"
  fi
}

terminate_tree() {
  local pid="$1"
  local sig="${2:-TERM}"
  local child
  if command -v pgrep >/dev/null 2>&1; then
    for child in $(pgrep -P "${pid}" 2>/dev/null || true); do
      terminate_tree "${child}" "${sig}"
    done
  fi
  kill "-${sig}" "${pid}" 2>/dev/null || true
}

terminate_group() {
  local pid="$1"
  local sig="${2:-TERM}"
  [[ -n "${pid}" ]] || return 0
  local pgid
  pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
  if [[ -n "${pgid}" && "${pgid}" != "${SELF_PGID}" ]]; then
    kill "-${sig}" -- "-${pgid}" 2>/dev/null || true
  fi
  terminate_tree "${pid}" "${sig}"
}

cleanup() {
  if [[ "${CLEANED_UP}" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - INT TERM EXIT

  terminate_group "${WEB_PID}" TERM
  terminate_group "${API_PID}" TERM

  local deadline=$((SECONDS + 3))
  while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    local alive=0
    if [[ -n "${WEB_PID}" ]] && kill -0 "${WEB_PID}" 2>/dev/null; then
      alive=1
    fi
    if [[ -n "${API_PID}" ]] && kill -0 "${API_PID}" 2>/dev/null; then
      alive=1
    fi
    [[ "${alive}" -eq 0 ]] && break
    sleep 0.1
  done

  terminate_group "${WEB_PID}" KILL
  terminate_group "${API_PID}" KILL
  [[ -n "${WEB_PID}" ]] && wait "${WEB_PID}" 2>/dev/null || true
  [[ -n "${API_PID}" ]] && wait "${API_PID}" 2>/dev/null || true
}

on_signal() {
  local exit_code="$1"
  cleanup
  exit "${exit_code}"
}

trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap cleanup EXIT

echo "JR AutoRAG dev environment"
echo "  API:      http://${API_HOST}:${API_PORT}"
echo "  API docs: http://${API_HOST}:${API_PORT}/docs"
echo "  Web UI:   http://localhost:${WEB_PORT}"

(
  cd "${ROOT_DIR}"
  PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::UserWarning:resource_tracker}" \
    PYTHONPATH="${API_DIR}" \
    spawn_in_group "${API_RUNNER[@]}" uvicorn app.main:app --reload --host "${API_HOST}" --port "${API_PORT}"
) &
API_PID=$!

(
  cd "${ROOT_DIR}"
  BUN_PUBLIC_API_BASE_URL="${BUN_PUBLIC_API_BASE_URL:-http://${API_HOST}:${API_PORT}}" \
    VITE_API_BASE_URL="${VITE_API_BASE_URL:-http://${API_HOST}:${API_PORT}}" \
    BUN_PUBLIC_BROWSER_API_BASE_URL="${BUN_PUBLIC_BROWSER_API_BASE_URL:-http://${API_HOST}:${API_PORT}}" \
    VITE_BROWSER_API_BASE_URL="${VITE_BROWSER_API_BASE_URL:-http://${API_HOST}:${API_PORT}}" \
    PORT="${WEB_PORT}" \
    spawn_in_group env \
      -u npm_command \
      -u npm_config_user_agent \
      -u npm_execpath \
      -u npm_node_execpath \
      bun dev
) &
WEB_PID=$!

while true; do
  if ! kill -0 "${API_PID}" 2>/dev/null; then
    api_status=0
    wait "${API_PID}" 2>/dev/null || api_status=$?
    printf 'API server (pid %s) exited unexpectedly (status %s); stopping dev environment.\n' "${API_PID}" "${api_status}" >&2
    if [[ "${api_status}" -eq 0 ]]; then
      api_status=1
    fi
    exit "${api_status}"
  fi
  if ! kill -0 "${WEB_PID}" 2>/dev/null; then
    web_status=0
    wait "${WEB_PID}" 2>/dev/null || web_status=$?
    printf 'Web server (pid %s) exited unexpectedly (status %s); stopping dev environment.\n' "${WEB_PID}" "${web_status}" >&2
    if [[ "${web_status}" -eq 0 ]]; then
      web_status=1
    fi
    exit "${web_status}"
  fi
  sleep 0.25
done
