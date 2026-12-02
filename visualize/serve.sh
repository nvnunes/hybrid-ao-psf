#!/usr/bin/env bash
set -euo pipefail

visualize_dir=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python="$visualize_dir/../.conda/bin/python"
server="$visualize_dir/backend/server.py"

if [[ ${1:-} == stop ]]; then
  shift
  usage="Usage: $0 stop [--port PORT]"
  if [[ $# -eq 1 && ( $1 == --help || $1 == -h ) ]]; then
    printf '%s\n' "$usage"
    exit 0
  fi

  port=8000
  if [[ $# -eq 2 && $1 == --port ]]; then
    port=$2
  elif [[ $# -ne 0 ]]; then
    printf '%s\n' "$usage" >&2
    exit 2
  fi
  if [[ ! $port =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    printf 'Expected a port from 1 to 65535.\n' >&2
    exit 2
  fi
  port=$((10#$port))

  if ! command -v lsof >/dev/null; then
    printf 'Stopping Visualize requires lsof.\n' >&2
    exit 1
  fi
  if ! pid=$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN); then
    printf 'No listener on port %s.\n' "$port"
    exit 0
  fi
  if [[ ! $pid =~ ^[0-9]+$ ]] ||
      ! server_command=$(ps -ww -p "$pid" -o command=) ||
      [[ $server_command != "$python $server "* ]]; then
    printf 'Cannot identify a single Visualize server from this checkout on port %s.\n' "$port" >&2
    exit 1
  fi
  kill -TERM "$pid"
  printf 'Sent TERM to Visualize on port %s (PID %s).\n' "$port" "$pid"
  exit 0
fi

exec "$python" "$server" --data-root "$visualize_dir/data" "$@"
