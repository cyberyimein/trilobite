#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CMD="${1:-run}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$CMD" in
  status)
    exec npm start -- bench status "$@"
    ;;
  reset)
    exec npm start -- bench reset "$@"
    ;;
  retry-failed)
    mkdir -p runs/bench-osworld-v2-108
    exec npm start -- bench run --retry-failed "$@" 2>&1 | tee -a runs/bench-osworld-v2-108/bench.log
    ;;
  run)
    mkdir -p runs/bench-osworld-v2-108
    exec npm start -- bench run "$@" 2>&1 | tee -a runs/bench-osworld-v2-108/bench.log
    ;;
  *)
    # Allow passing flags directly (e.g. ./scripts/run-bench.sh --limit 10)
    mkdir -p runs/bench-osworld-v2-108
    exec npm start -- bench run "$CMD" "$@" 2>&1 | tee -a runs/bench-osworld-v2-108/bench.log
    ;;
esac
