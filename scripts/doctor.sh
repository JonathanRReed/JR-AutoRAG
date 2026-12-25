#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_DIR="${ROOT_DIR}/api"
JSON_MODE=0
CHECKS_FILE="$(mktemp)"

cleanup() {
  rm -f "${CHECKS_FILE}"
}
trap cleanup EXIT

for arg in "$@"; do
  case "${arg}" in
    --json) JSON_MODE=1 ;;
    -h|--help)
      printf 'Usage: bash scripts/doctor.sh [--json]\nExits 1 when a check fails, 0 otherwise.\n'
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "${arg}" >&2
      exit 2
      ;;
  esac
done

python_bin() {
  if [[ -x "${API_DIR}/.venv/bin/python" ]]; then
    printf '%s\n' "${API_DIR}/.venv/bin/python"
  elif [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    printf '%s\n' "${ROOT_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    return 1
  fi
}

add_check() {
  local id="$1"
  local status="$2"
  local message="$3"
  local detail="${4:-}"
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    printf '{"id":"%s","status":"%s","message":"%s","detail":"%s"}\n' \
      "${id}" "${status}" "${message}" "${detail}" >> "${CHECKS_FILE}"
    return
  fi
  "${py}" - "${CHECKS_FILE}" "${id}" "${status}" "${message}" "${detail}" <<'PY'
import json
import sys

path, check_id, status, message, detail = sys.argv[1:6]
with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({
        "id": check_id,
        "status": status,
        "message": message,
        "detail": detail,
    }, sort_keys=True) + "\n")
PY
}

version_at_least() {
  local actual="$1"
  local minimum="$2"
  local py
  py="$(python_bin 2>/dev/null || true)"
  [[ -n "${py}" ]] || return 1
  "${py}" - "${actual}" "${minimum}" <<'PY'
import re
import sys

def parts(value: str) -> tuple[int, ...]:
    found = re.findall(r"\d+", value)
    return tuple(int(item) for item in found[:3])

actual = parts(sys.argv[1])
minimum = parts(sys.argv[2])
raise SystemExit(0 if actual >= minimum else 1)
PY
}

bun_version() {
  if [[ "${npm_config_user_agent:-}" =~ bun/([^[:space:]]+) ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return
  fi
  local bun_bin
  bun_bin="$(command -v bun 2>/dev/null || true)"
  [[ -n "${bun_bin}" ]] || return 1
  env \
    -u npm_command \
    -u npm_config_user_agent \
    -u npm_execpath \
    -u npm_node_execpath \
    "${bun_bin}" --version 2>/dev/null
}

check_bun() {
  if ! command -v bun >/dev/null 2>&1; then
    add_check "bun" "fail" "Bun is not installed" "Install Bun 1.5 or newer, then run bun install."
    return
  fi
  local version
  version="$(bun_version || true)"
  version="${version:-unknown}"
  if version_at_least "${version}" "1.5.0"; then
    add_check "bun" "pass" "Bun ${version} is available" "$(command -v bun)"
  else
    add_check "bun" "warn" "Bun ${version} is older than the recommended 1.5.0" "Upgrade Bun before production installs."
  fi
}

check_python() {
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    add_check "python" "fail" "Python 3 is not available" "Install Python 3.11 or newer."
    return
  fi
  local version
  version="$("${py}" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
  if version_at_least "${version}" "3.11.0"; then
    add_check "python" "pass" "Python ${version} is available" "${py}"
  else
    add_check "python" "fail" "Python ${version} is older than 3.11" "${py}"
  fi
}

check_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    add_check "uv" "warn" "uv is not installed" "Install uv, then run uv sync --project api --all-groups --inexact."
    return
  fi
  local version
  version="$(uv --version 2>/dev/null | awk '{print $2}')"
  version="${version:-unknown}"
  add_check "uv" "pass" "uv ${version} is available" "$(command -v uv)"
}

check_api_dependencies() {
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    add_check "api_dependencies" "fail" "Cannot check API dependencies without Python" "Install Python dependencies with uv sync --project api --all-groups --inexact."
    return
  fi
  if (cd "${API_DIR}" && "${py}" - <<'PY' >/dev/null 2>&1
import importlib

for module in ("fastapi", "pydantic", "httpx", "numpy", "tokenizers"):
    importlib.import_module(module)
PY
  ); then
    add_check "api_dependencies" "pass" "Core API dependencies import successfully" "Checked FastAPI, Pydantic, httpx, NumPy, and tokenizers."
  else
    add_check "api_dependencies" "fail" "Core API dependencies are missing" "Run uv sync --project api --all-groups --inexact."
  fi
}

check_ml_extras() {
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    add_check "ml_extras" "warn" "Skipped optional ML extras check without Python" "Install optional ML extras with uv sync --project api --all-groups --inexact --extra ml (or bun run api:sync:ml)."
    return
  fi
  local extra_name extra_status
  while IFS='=' read -r extra_name extra_status; do
    [[ -n "${extra_name}" ]] || continue
    if [[ "${extra_status}" == "installed" ]]; then
      add_check "ml_${extra_name}" "pass" "Optional ML extra ${extra_name} is installed" "Detected via Python importlib."
    else
      add_check "ml_${extra_name}" "warn" "Optional ML extra ${extra_name} is not installed" "Core readiness is unaffected; install with uv sync --project api --all-groups --inexact --extra ml (or bun run api:sync:ml)."
    fi
  done < <(
    cd "${API_DIR}" && "${py}" - <<'PY' 2>/dev/null || true
import importlib.util

for module in ("sentence_transformers", "docling"):
    status = "installed" if importlib.util.find_spec(module) is not None else "missing"
    print(f"{module}={status}")
PY
  )
}

check_search_model() {
  local py status
  py="$(python_bin 2>/dev/null || true)"
  [[ -n "${py}" ]] || return 0
  status="$(cd "${API_DIR}" && "${py}" - <<'PY' 2>/dev/null || true
from importlib.util import find_spec
from pathlib import Path

from app.model_store import LIGHT_MODELS, chosen_models, installed

name = chosen_models()[0]
if name in LIGHT_MODELS:
    print("ready" if installed(name) else "bun run models:get", name, sep="|")
else:
    from huggingface_hub import try_to_load_from_cache

    from app.embedding_profiles import EMBEDDING_PROFILES

    profile = EMBEDDING_PROFILES.get(name)
    config = try_to_load_from_cache(name, "config.json", revision=profile.revision if profile else None)
    here = isinstance(config, str) and any(Path(config).parent.glob("*.safetensors"))
    steps = ([] if find_spec("sentence_transformers") else ["bun run api:sync:ml"]) + ([] if here else ["bun run models:get"])
    print(", then ".join(steps) or "ready", name, sep="|")
PY
  )"
  case "${status}" in
    ready\|*) add_check "search_model" "pass" "The search model is on this computer" "${status#*|}" ;;
    *\|*) add_check "search_model" "warn" "The search model is not ready on this computer, so search goes by keywords only" "For ${status#*|} run: ${status%%|*}" ;;
  esac
}

check_command() {
  local id="$1"
  local label="$2"
  local command_name="$3"
  local install_hint="$4"
  if command -v "${command_name}" >/dev/null 2>&1; then
    add_check "${id}" "pass" "${label} is available" "$(command -v "${command_name}")"
  else
    add_check "${id}" "warn" "${label} is not installed" "${install_hint}"
  fi
}

check_darkline() {
  if [[ -n "${AUTORAG_DARKLINE_PATH:-}" ]]; then
    if [[ -f "${AUTORAG_DARKLINE_PATH}" && -x "${AUTORAG_DARKLINE_PATH}" ]]; then
      add_check "pdf_darkline" "pass" "Darkline PDF reader is set via AUTORAG_DARKLINE_PATH" "${AUTORAG_DARKLINE_PATH} (checksum not checked)"
    else
      add_check "pdf_darkline" "warn" "AUTORAG_DARKLINE_PATH does not point to an executable file" "${AUTORAG_DARKLINE_PATH} (built-in PDF reader will be used)"
    fi
    return
  fi

  local data_dir="${JR_DATA_DIR:-${ROOT_DIR}/data}"
  local darkline_bin="${data_dir}/tools/darkline"
  if [[ ! -e "${darkline_bin}" ]]; then
    add_check "pdf_darkline" "warn" "Optional Darkline PDF reader is not installed" "Run bun run pdf:sync for better tables and columns; built-in PDF reader stays active."
    return
  fi
  if [[ ! -f "${darkline_bin}" || ! -x "${darkline_bin}" ]]; then
    add_check "pdf_darkline" "warn" "Darkline path exists but is not executable" "${darkline_bin}; run bun run pdf:sync."
    return
  fi
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    add_check "pdf_darkline" "warn" "Darkline is present but could not be verified without Python" "${darkline_bin}"
    return
  fi
  local status
  status="$("${py}" - "${ROOT_DIR}/api/app/core/darkline.py" "${darkline_bin}" <<'PY' 2>/dev/null || printf 'error'
import importlib.util
import sys
from pathlib import Path

mod_path, bin_path = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("jr_darkline_doctor", mod_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
release = mod.current_release()
if release is None:
    print("unsupported")
elif mod.sha256_file(bin_path) == release.binary_sha256:
    print(f"ok|{mod.DARKLINE_VERSION}|{release.target}")
else:
    print(f"mismatch|{mod.DARKLINE_VERSION}")
PY
  )"
  case "${status}" in
    ok\|*)
      local rest="${status#ok|}"
      local version="${rest%%|*}"
      add_check "pdf_darkline" "pass" "Darkline ${version} PDF reader is installed" "${darkline_bin}"
      ;;
    mismatch\|*)
      add_check "pdf_darkline" "warn" "Darkline binary does not match expected ${status#mismatch|} checksum" "Run bun run pdf:sync to reinstall; built-in PDF reader will be used until fixed."
      ;;
    unsupported)
      add_check "pdf_darkline" "warn" "Darkline binary is present on an unsupported platform" "Built-in PDF reader will be used."
      ;;
    *)
      add_check "pdf_darkline" "warn" "Could not verify Darkline binary checksum" "${darkline_bin}"
      ;;
  esac
}

check_port() {
  local id="$1"
  local label="$2"
  local port="$3"
  if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1; then
    add_check "${id}" "warn" "${label} port ${port} is already in use" "Set API_PORT or PORT to an available port before starting."
  else
    add_check "${id}" "pass" "${label} port ${port} is available" ""
  fi
}

is_truthy() {
  local lowered
  lowered="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  [[ "${lowered}" =~ ^(1|true|yes|on)$ ]]
}

is_falsy() {
  local lowered
  lowered="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  [[ "${lowered}" =~ ^(0|false|no|off)$ ]]
}

check_writable_dir() {
  local id="$1"
  local label="$2"
  local dir_path="$3"
  if [[ -d "${dir_path}" ]]; then
    if [[ -w "${dir_path}" ]]; then
      add_check "${id}" "pass" "${label} is writable" "${dir_path}"
    else
      add_check "${id}" "fail" "${label} is not writable" "${dir_path}"
    fi
    return
  fi
  if [[ -e "${dir_path}" ]]; then
    add_check "${id}" "fail" "${label} path exists and is not a directory" "${dir_path}"
    return
  fi
  local ancestor
  ancestor="$(dirname "${dir_path}")"
  while [[ ! -e "${ancestor}" && "${ancestor}" != "/" && "${ancestor}" != "." ]]; do
    local next_ancestor
    next_ancestor="$(dirname "${ancestor}")"
    [[ "${next_ancestor}" == "${ancestor}" ]] && break
    ancestor="${next_ancestor}"
  done
  if [[ -d "${ancestor}" && -w "${ancestor}" ]]; then
    add_check "${id}" "pass" "${label} can be created" "${dir_path} (writable ancestor: ${ancestor})"
  else
    add_check "${id}" "fail" "${label} is not writable" "${dir_path}"
  fi
}

check_data_dir() {
  local data_dir="${JR_DATA_DIR:-${ROOT_DIR}/data}"
  check_writable_dir "data_dir" "Data directory" "${data_dir}"
  if [[ -n "${JR_DATA_DIR:-}" ]]; then
    if [[ -d "${API_DIR}/data" && -w "${API_DIR}/data" ]]; then
      add_check "api_data_dir" "pass" "API data directory is writable (unused while JR_DATA_DIR is set)" "${API_DIR}/data"
    else
      add_check "api_data_dir" "pass" "API data directory is unused because JR_DATA_DIR is set" "JR_DATA_DIR=${JR_DATA_DIR}"
    fi
  else
    check_writable_dir "api_data_dir" "API data directory" "${API_DIR}/data"
  fi
}

check_watch_dirs() {
  if [[ -z "${AUTORAG_WATCH_DIRS:-}" ]]; then
    return
  fi
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    add_check "watch_dirs" "warn" "Skipped AUTORAG_WATCH_DIRS check without Python" "${AUTORAG_WATCH_DIRS}"
    return
  fi
  local result
  result="$("${py}" - "${AUTORAG_WATCH_DIRS}" <<'PY'
import os
import sys
from pathlib import Path

raw = sys.argv[1]
parts = []
for chunk in raw.split(","):
    chunk = chunk.strip()
    if not chunk:
        continue
    for item in chunk.split(os.pathsep):
        item = item.strip()
        if item:
            parts.append(item)

if not parts:
    print("empty")
    raise SystemExit(0)

issues = []
ok_count = 0
for item in parts:
    p = Path(os.path.expanduser(item))
    if not p.exists():
        issues.append(f"missing:{p}")
    elif not p.is_dir():
        issues.append(f"not_dir:{p}")
    else:
        try:
            with os.scandir(p) as it:
                next(it, None)
            ok_count += 1
        except OSError as exc:
            issues.append(f"unreadable:{p} ({exc})")

if issues:
    print("warn|" + "; ".join(issues))
else:
    print(f"pass|{ok_count} directory(s) readable")
PY
  )"
  case "${result}" in
    empty)
      return
      ;;
    pass\|*)
      add_check "watch_dirs" "pass" "Configured watched directories are readable" "${result#pass|}"
      ;;
    warn\|*)
      add_check "watch_dirs" "warn" "One or more AUTORAG_WATCH_DIRS entries are unavailable" "${result#warn|}"
      ;;
  esac
}

check_auth_env() {
  if is_truthy "${AUTORAG_AUTH_ENABLED:-false}" && [[ -z "${AUTORAG_API_KEYS:-}${AUTORAG_WRITE_KEYS:-}${AUTORAG_READ_KEYS:-}" ]]; then
    add_check "auth_keys" "fail" "Auth is enabled but no API key is set" "Set AUTORAG_API_KEYS before exposing the API."
  else
    add_check "auth_keys" "pass" "Auth environment is internally consistent" "AUTORAG_AUTH_ENABLED=${AUTORAG_AUTH_ENABLED:-false}"
  fi
}

check_security_posture() {
  local exposed=0
  local auth_enabled=0
  local keys_configured=0
  local rate_enabled=1
  local wildcard_cors=0
  local default_rate="true"

  is_truthy "${AUTORAG_EXPOSE:-false}" && exposed=1
  is_truthy "${AUTORAG_AUTH_ENABLED:-false}" && auth_enabled=1
  [[ -n "${AUTORAG_API_KEYS:-}${AUTORAG_WRITE_KEYS:-}${AUTORAG_READ_KEYS:-}" ]] && keys_configured=1
  is_truthy "${JR_DEMO_MODE:-false}" && default_rate="false"
  if is_falsy "${AUTORAG_RATE_LIMIT_ENABLED:-${default_rate}}"; then
    rate_enabled=0
  fi
  case ",${AUTORAG_ALLOWED_ORIGINS:-}," in
    *,\*,*) wildcard_cors=1 ;;
  esac

  if [[ "${exposed}" -eq 1 && ( "${auth_enabled}" -eq 0 || "${keys_configured}" -eq 0 ) ]]; then
    add_check "security_posture" "fail" "Exposed mode is not safe without API-key auth" "Set AUTORAG_AUTH_ENABLED=true and AUTORAG_API_KEYS before AUTORAG_EXPOSE=true."
  elif [[ "${exposed}" -eq 1 && "${rate_enabled}" -eq 0 ]]; then
    add_check "security_posture" "fail" "Exposed mode is not safe without rate limiting" "Set AUTORAG_RATE_LIMIT_ENABLED=true before client-network installs."
  elif [[ "${exposed}" -eq 1 && "${wildcard_cors}" -eq 1 ]]; then
    add_check "security_posture" "fail" "Exposed mode must not use wildcard CORS" "Set AUTORAG_ALLOWED_ORIGINS to exact trusted origins."
  elif [[ "${auth_enabled}" -eq 0 ]]; then
    add_check "security_posture" "warn" "Security posture is local-demo only" "Enable API-key auth before a client install."
  else
    add_check "security_posture" "pass" "Security posture is ready for guarded local install" "Auth=${auth_enabled}, exposed=${exposed}, rate_limit=${rate_enabled}"
  fi
}

check_provider() {
  if is_truthy "${JR_DOCTOR_SKIP_PROVIDERS:-0}"; then
    add_check "local_providers" "warn" "Local provider check skipped" "Unset JR_DOCTOR_SKIP_PROVIDERS to check Ollama and LM Studio."
    return
  fi
  if ! command -v curl >/dev/null 2>&1; then
    add_check "local_providers" "warn" "curl is unavailable, provider discovery was skipped" "Install curl or use the in-app provider scan."
    return
  fi
  local ollama_ok=0
  local lmstudio_ok=0
  curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && ollama_ok=1 || true
  curl -fsS --max-time 2 http://127.0.0.1:1234/v1/models >/dev/null 2>&1 && lmstudio_ok=1 || true
  if [[ "${ollama_ok}" -eq 1 || "${lmstudio_ok}" -eq 1 ]]; then
    add_check "local_providers" "pass" "At least one local model provider is reachable" "Ollama=${ollama_ok}, LM Studio=${lmstudio_ok}"
  else
    add_check "local_providers" "warn" "No local model provider is reachable" "Start Ollama on 11434 or LM Studio on 1234 for generated answers."
  fi
}

emit_report() {
  local py
  py="$(python_bin 2>/dev/null || true)"
  if [[ -z "${py}" ]]; then
    printf 'Python is required to render the doctor report.\n' >&2
    exit 1
  fi
  "${py}" - "${CHECKS_FILE}" "${JSON_MODE}" <<'PY'
from __future__ import annotations

import datetime as dt
import json
import sys

checks_path = sys.argv[1]
json_mode = sys.argv[2] == "1"

checks = []
with open(checks_path, encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if line:
            checks.append(json.loads(line))

status = "pass"
if any(item["status"] == "fail" for item in checks):
    status = "fail"
elif any(item["status"] == "warn" for item in checks):
    status = "warn"

payload = {
    "product": "JR AutoRAG",
    # timezone.utc, not dt.UTC: this must also run on the old Python it reports.
    "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "summary": {
        "status": status,
        "passed": sum(1 for item in checks if item["status"] == "pass"),
        "warnings": sum(1 for item in checks if item["status"] == "warn"),
        "failed": sum(1 for item in checks if item["status"] == "fail"),
    },
    "checks": checks,
}

if json_mode:
    print(json.dumps(payload, indent=2, sort_keys=True))
else:
    print("JR AutoRAG Doctor")
    print(f"Summary: {payload['summary']['status'].upper()} "
          f"({payload['summary']['passed']} pass, "
          f"{payload['summary']['warnings']} warn, "
          f"{payload['summary']['failed']} fail)")
    for item in checks:
        detail = f" [{item['detail']}]" if item.get("detail") else ""
        print(f"- {item['status'].upper():4} {item['id']}: {item['message']}{detail}")

# The report is always written. The exit code says whether a check failed.
sys.exit(1 if status == "fail" else 0)
PY
}

check_bun
check_python
check_uv
check_api_dependencies
check_ml_extras
check_search_model
check_command "ocr_tesseract" "Tesseract OCR" "tesseract" "Install tesseract for scanned PDF OCR."
check_command "ocr_poppler" "Poppler PDF tools" "pdftotext" "Install poppler for PDF text extraction and preview."
check_darkline
check_port "port_api" "API" "${API_PORT:-8000}"
check_port "port_web" "Web" "${PORT:-3000}"
check_data_dir
check_watch_dirs
check_auth_env
check_security_posture
check_provider
emit_report
