#!/usr/bin/env bash
set -euo pipefail

visualize_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "$visualize_dir/../.conda/bin/python" "$visualize_dir/backend/server.py" \
  --data-root "$visualize_dir/data" "$@"
