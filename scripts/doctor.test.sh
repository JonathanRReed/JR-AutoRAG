#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# doctor writes its report whatever it finds, and exits 1 when a check failed.
# This machine may have a failed check, so each run records the exit code and
# the two are compared: 1 with a "fail" summary, 0 with any other.
DOCTOR_EXIT=0
run_doctor() {
  local out="$1"
  shift
  DOCTOR_EXIT=0
  bash "${ROOT_DIR}/scripts/doctor.sh" "$@" > "${out}" || DOCTOR_EXIT=$?
}
exit_matches_report() {
  python3 - "$1" "${DOCTOR_EXIT}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    status = json.load(handle)["summary"]["status"]
expected = 1 if status == "fail" else 0
assert int(sys.argv[2]) == expected, f"summary {status!r} but exit code {sys.argv[2]}"
PY
}

json_file="${TMP_DIR}/doctor.json"
JR_DOCTOR_SKIP_PROVIDERS=1 run_doctor "${json_file}" --json
if [[ ! -s "${json_file}" ]]; then
  printf 'doctor JSON output was empty\n' >&2
  JR_DOCTOR_SKIP_PROVIDERS=1 bash "${ROOT_DIR}/scripts/doctor.sh" --json >&2 || true
  exit 1
fi
exit_matches_report "${json_file}"

python3 - "${json_file}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
assert payload["product"] == "JR AutoRAG"
assert payload["summary"]["status"] in {"pass", "warn", "fail"}
checks = {item["id"]: item for item in payload["checks"]}
required = {
    "bun",
    "python",
    "uv",
    "api_dependencies",
    "ocr_tesseract",
    "ocr_poppler",
    "pdf_darkline",
    "port_api",
    "port_web",
    "data_dir",
    "security_posture",
}
missing = required - checks.keys()
assert not missing, f"missing checks: {sorted(missing)}"
for item in checks.values():
    assert item["status"] in {"pass", "warn", "fail"}
    assert item["message"]
PY

human_output="$(JR_DOCTOR_SKIP_PROVIDERS=1 bash "${ROOT_DIR}/scripts/doctor.sh" || true)"
[[ "${human_output}" == *"JR AutoRAG Doctor"* ]]
[[ "${human_output}" == *"Summary:"* ]]

lifecyle_json_file="${TMP_DIR}/doctor-lifecycle.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  npm_config_user_agent="bun/1.5.0 npm/? node/v26.0.0 darwin arm64" \
  npm_command="run-script" \
  run_doctor "${lifecyle_json_file}" --json
exit_matches_report "${lifecyle_json_file}"
python3 - "${lifecyle_json_file}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
bun_check = next(item for item in payload["checks"] if item["id"] == "bun")
assert "Bun  " not in bun_check["message"]
assert "unknown" not in bun_check["message"].lower()
PY

exposed_json_file="${TMP_DIR}/doctor-exposed.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  AUTORAG_EXPOSE=true \
  AUTORAG_AUTH_ENABLED=false \
  run_doctor "${exposed_json_file}" --json
# Exposed without authentication is a failed check on every machine.
if [[ "${DOCTOR_EXIT}" -ne 1 ]]; then
  printf 'doctor exited %s with a failed check; expected 1\n' "${DOCTOR_EXIT}" >&2
  exit 1
fi
python3 - "${exposed_json_file}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
security = checks["security_posture"]
assert security["status"] == "fail"
assert "exposed" in security["message"].lower()
PY

# Case-insensitive AUTORAG_EXPOSE=TRUE without auth must also fail.
exposed_upper_json="${TMP_DIR}/doctor-exposed-upper.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  AUTORAG_EXPOSE=TRUE \
  AUTORAG_AUTH_ENABLED=FALSE \
  run_doctor "${exposed_upper_json}" --json
if [[ "${DOCTOR_EXIT}" -ne 1 ]]; then
  printf 'doctor exited %s for AUTORAG_EXPOSE=TRUE without auth; expected 1\n' "${DOCTOR_EXIT}" >&2
  exit 1
fi
python3 - "${exposed_upper_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["security_posture"]["status"] == "fail"
PY

# Nested non-existent JR_DATA_DIR walks up to nearest writable ancestor and does not hard-fail api_data_dir.
nested_data_json="${TMP_DIR}/doctor-nested-data.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  JR_DATA_DIR="${TMP_DIR}/nested/a/b/data" \
  run_doctor "${nested_data_json}" --json
exit_matches_report "${nested_data_json}"
python3 - "${nested_data_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["data_dir"]["status"] == "pass", checks["data_dir"]
assert checks["api_data_dir"]["status"] == "pass", checks["api_data_dir"]
assert "watch_dirs" not in checks
PY

# Optional AUTORAG_WATCH_DIRS check passes for existing dir and warns for missing dir.
watch_ok_dir="${TMP_DIR}/watch-ok"
mkdir -p "${watch_ok_dir}"
watch_ok_json="${TMP_DIR}/doctor-watch-ok.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  AUTORAG_WATCH_DIRS="${watch_ok_dir}" \
  run_doctor "${watch_ok_json}" --json
exit_matches_report "${watch_ok_json}"
python3 - "${watch_ok_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["watch_dirs"]["status"] == "pass", checks["watch_dirs"]
PY

watch_missing_json="${TMP_DIR}/doctor-watch-missing.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  AUTORAG_WATCH_DIRS="${TMP_DIR}/does-not-exist" \
  run_doctor "${watch_missing_json}" --json
exit_matches_report "${watch_missing_json}"
python3 - "${watch_missing_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["watch_dirs"]["status"] == "warn", checks["watch_dirs"]
PY

# Without a downloaded search model the doctor says so and names the command.
no_model_json="${TMP_DIR}/doctor-no-model.json"
JR_DOCTOR_SKIP_PROVIDERS=1 JR_DATA_DIR="${TMP_DIR}/no-model" HF_HOME="${TMP_DIR}/no-hf" HF_HUB_CACHE="${TMP_DIR}/no-hf" \
  run_doctor "${no_model_json}" --json
python3 - "${no_model_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    checks = {item["id"]: item for item in json.load(handle)["checks"]}
if checks["api_dependencies"]["status"] == "pass":  # The model check needs the app's packages.
    found = checks["search_model"]
    assert found["status"] == "warn" and "bun run models:get" in json.dumps(found), found
PY

# Darkline check warns on a bad checksum in tools/darkline and passes with AUTORAG_DARKLINE_PATH.
dl_data_dir="${TMP_DIR}/dl-data"
mkdir -p "${dl_data_dir}/tools"
printf '#!/bin/sh\necho fake\n' > "${dl_data_dir}/tools/darkline"
chmod +x "${dl_data_dir}/tools/darkline"
dl_bad_json="${TMP_DIR}/doctor-darkline-bad.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  JR_DATA_DIR="${dl_data_dir}" \
  run_doctor "${dl_bad_json}" --json
exit_matches_report "${dl_bad_json}"
python3 - "${dl_bad_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["pdf_darkline"]["status"] == "warn", checks["pdf_darkline"]
assert "checksum" in checks["pdf_darkline"]["message"].lower()
PY

dl_override_json="${TMP_DIR}/doctor-darkline-override.json"
JR_DOCTOR_SKIP_PROVIDERS=1 \
  AUTORAG_DARKLINE_PATH="${dl_data_dir}/tools/darkline" \
  run_doctor "${dl_override_json}" --json
exit_matches_report "${dl_override_json}"
python3 - "${dl_override_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)
checks = {item["id"]: item for item in payload["checks"]}
assert checks["pdf_darkline"]["status"] == "pass", checks["pdf_darkline"]
assert "AUTORAG_DARKLINE_PATH" in checks["pdf_darkline"]["message"]
PY
