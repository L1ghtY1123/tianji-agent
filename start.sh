#!/usr/bin/env bash
set -euo pipefail
case "${1:-configured}" in
  configured) ;;
  simulation)
    export LUNA_BASE_URL="${TIANJI_SIM_BASE_URL:-ws://${TIANJI_SIM_CONSOLE_IP:-${TIANJI_SIM_PREFIX:-172.29.79}.2}:8000}"
    export LUNA_BASE_PUBLIC_URL="${TIANJI_SIM_BASE_PUBLIC_URL:-http://127.0.0.1:8000}" ;;
  real)
    export LUNA_BASE_URL="${TIANJI_REAL_BASE_URL:-ws://127.0.0.1:8000}"
    export LUNA_BASE_PUBLIC_URL="${TIANJI_REAL_BASE_PUBLIC_URL:-http://127.0.0.1:18000}" ;;
  *) echo 'Usage: bash start.sh [simulation|real]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Usage: bash start.sh [simulation|real]' >&2; exit 2; }
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/scripts/demo-service.sh" start
