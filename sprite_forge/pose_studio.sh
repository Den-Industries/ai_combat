#!/usr/bin/env bash
# Starts the pose studio and opens it in the browser.   ./pose_studio.sh [port]
PORT="${1:-8765}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/../zenv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"

cd "$HERE" || exit 1
if curl -s -o /dev/null "http://127.0.0.1:$PORT/api/library"; then
  echo "the pose studio is already running: http://127.0.0.1:$PORT"
else
  "$PY" pose_studio.py --port "$PORT" &
  for _ in $(seq 1 30); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/api/library" && break
    sleep 0.5
  done
fi

URL="http://127.0.0.1:$PORT"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) cmd.exe //c start "" "$URL" ;;
  Darwin) open "$URL" ;;
  *) xdg-open "$URL" >/dev/null 2>&1 || true ;;
esac
wait
