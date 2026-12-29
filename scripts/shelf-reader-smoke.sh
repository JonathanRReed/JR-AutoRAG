#!/usr/bin/env bash
# One server, three shelves and two people, as docs/shelves.md describes it. Each person's container holds only their own shelves.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_IMAGE="${API_IMAGE:-jr-autorag-api:local}"
READER_IMAGE="${READER_IMAGE:-jr-shelf-reader:local}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

docker build -t "${READER_IMAGE}" -f "${ROOT_DIR}/api/Dockerfile.reader" "${ROOT_DIR}/api"

mkdir -p "${TMP_DIR}/shelves"
builds=()
for shelf in office:canteen family:custody tax:refund; do
  name="${shelf%%:*}"
  mkdir -p "${TMP_DIR}/files/${name}"
  echo "The ${shelf##*:} rules apply from March. The notice period is three months." >"${TMP_DIR}/files/${name}/${shelf##*:}.txt"
  docker run --rm --network none --user "$(id -u):$(id -g)" -e JR_SHELVES_DIR=/shelves -e JR_DATA_DIR=/tmp/data \
    -v "${TMP_DIR}/files/${name}:/files:ro" -v "${TMP_DIR}/shelves:/shelves" \
    "${API_IMAGE}" python -m app.cli shelf build /files --name "${name}" >/dev/null &
  builds+=($!)
done
for build in "${builds[@]}"; do wait "${build}"; done

# reader "SHELF ..." ARGUMENTS
reader() {
  local mounts=() name
  for name in $1; do mounts+=(-v "${TMP_DIR}/shelves/${name}:/shelves/${name}:ro"); done
  docker run --rm -i --read-only --network none --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" "${mounts[@]}" "${READER_IMAGE}" "${@:2}"
}

reader "office family" search "notice period" >"${TMP_DIR}/anna.json"
reader "office tax" search "notice period" >"${TMP_DIR}/ben.json"
reader "office tax" status >"${TMP_DIR}/ben-status.json"
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"find","arguments":{"words":"notice period"}}}' |
  reader "office tax" mcp >"${TMP_DIR}/ben-mcp.json"

python3 - "${TMP_DIR}" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
anna, ben, status = (json.loads((folder / name).read_text()) for name in ("anna.json", "ben.json", "ben-status.json"))
assert {one["shelf"] for one in anna["results"]} == {"office", "family"}, anna
assert {one["shelf"] for one in ben["results"]} == {"office", "tax"}, ben
assert {one["name"] for one in status["index"]["shelves"]} == {"office", "tax"}, status
over_mcp = (folder / "ben-mcp.json").read_text()
assert "refund.txt" in over_mcp and "canteen.txt" in over_mcp, over_mcp
for name in ("ben.json", "ben-status.json", "ben-mcp.json"):
    assert "custody" not in (folder / name).read_text(), name
PY

echo "shelf_reader_smoke=pass"
