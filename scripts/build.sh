#!/usr/bin/env bash
set -eu

while IFS='=' read -r name _; do
  case "$name" in
    npm_*) unset "$name" ;;
  esac
done < <(env)

if command -v bun >/dev/null 2>&1; then
  BUN_BIN="$(command -v bun)"
elif [ -x /opt/homebrew/bin/bun ]; then
  BUN_BIN=/opt/homebrew/bin/bun
elif [ -x /usr/local/bin/bun ]; then
  BUN_BIN=/usr/local/bin/bun
else
  printf 'bun is required to run the production build.\n' >&2
  exit 127
fi

exec "$BUN_BIN" run ./build.ts "$@"
