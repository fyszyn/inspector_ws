#!/usr/bin/env bash
set -euo pipefail

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS_DIR"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

set +u
source /opt/ros/humble/setup.bash
source "$WS_DIR/install/setup.bash"
source "$WS_DIR/.venv/bin/activate"
set -u

export SOURCE="${SOURCE:-gazebo}"
export ADMIN_PASSCODE="${ADMIN_PASSCODE:-space-admin}"
export PYTHONPATH="$WS_DIR:${PYTHONPATH:-}"

exec uvicorn core.server:app --host "${GATEWAY_HOST:-0.0.0.0}" --port "${GATEWAY_PORT:-8000}"
