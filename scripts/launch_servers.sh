#!/usr/bin/env bash
# The Python supervisor reads enabled models and ports from the selected preset.
set -euo pipefail
cd "$(dirname "$0")/.."
session=${VLFM_SESSION:-vlfm-efficient}
tmux new-session -d -s "$session" -c "$PWD" "$(command -v python)" -u scripts/launch_servers.py "$@"
printf 'Attach with tmux attach -t %q and press Ctrl-C to stop the workers.\n' "$session"
