#!/usr/bin/env bash
# FPV Track - launcher.
#
#   ./run.sh              set up on first run, start, open the browser
#   ./run.sh --no-open    do not open a browser window
#   ./run.sh --port 8080  use another port (default 3100)
#
# Runs entirely on this computer. Recordings are read where they are; what is
# worked out from them is kept in ~/.cache/fpv-track (FPV_TRACK_DIR to change).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
say() { printf '[fpv-track] %s\n' "$*"; }

if ! command -v python3 >/dev/null 2>&1; then
  say "Python 3 is required:  sudo apt install python3 python3-venv"
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  say "ffmpeg is required:  sudo apt install ffmpeg"
  exit 1
fi
# The Python packages, in an environment of this project's own, set up once.
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
  say "Setting up (Python packages, this is done once and can take a few minutes)..."
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install --quiet -r requirements.txt
  touch .venv/.ready
fi

OPEN="--open"
ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--no-open" ]; then OPEN=""; else ARGS+=("$arg"); fi
done
# exec: Ctrl+C reaches the server directly, which then stops the job it is running.
exec .venv/bin/python -m fpvtrack.server $OPEN "${ARGS[@]+"${ARGS[@]}"}"
