#!/usr/bin/env bash
# The monitoring page of the 3090 server on this machine:  ./monitor.sh      then open  http://127.0.0.1:8780
#
# It (1) starts the dashboard on the server when it is not running, (2) opens an SSH tunnel to it (and gives the server the
# Ollama of this machine back, for the VLM), (3) keeps the tunnel alive: when the connection drops it is opened again.
# Leave this window open (or run it with  nohup ./monitor.sh > /dev/null 2>&1 & ).
SERVER="${SERVER:-ssh@192.168.0.101}"
PORT="${PORT:-8780}"
OPTS="-o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=10"

listening() { ssh $OPTS "$SERVER" "netstat -ano | findstr :$PORT | findstr LISTENING" 2>/dev/null | grep -q LISTENING; }

start_dashboard() {
  cat > /tmp/dash.cmd <<EOF
@echo off
cd /d D:\\ai_combat\\sprite_forge
D:\\ai_combat\\ComfyUI_windows_portable\\python_embeded\\python.exe dashboard.py --port $PORT --log-dir D:\\ai_combat\\logs --log D:\\ai_combat\\ComfyUI_windows_portable\\comfyui_boot.log --art-progress D:\\ai_combat\\art_out\\progress.json > D:\\ai_combat\\dashboard.out 2>&1
EOF
  scp -q $OPTS /tmp/dash.cmd "$SERVER:D:/ai_combat/dash.cmd"
  ssh $OPTS "$SERVER" 'wmic process call create "cmd /c D:\ai_combat\dash.cmd"' >/dev/null 2>&1
}

url="http://127.0.0.1:$PORT"
while true; do
  if ! ssh $OPTS "$SERVER" "echo up" >/dev/null 2>&1; then
    echo "$(date +%T) the server does not answer, waiting..."; sleep 15; continue
  fi
  if ! listening; then echo "$(date +%T) starting the dashboard on the server"; start_dashboard; sleep 6; fi
  echo "$(date +%T) the monitoring page: $url"
  [ -z "${OPENED:-}" ] && { OPENED=1; case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) cmd.exe //c start "" "$url";; Darwin) open "$url";; *) xdg-open "$url" >/dev/null 2>&1;; esac; }
  # the dashboard here, the Ollama of this machine there (the VLM of the pipeline on the server reads the photos with it)
  ssh $OPTS -o ExitOnForwardFailure=yes -N -L "$PORT:127.0.0.1:$PORT" -R 11434:127.0.0.1:11434 "$SERVER"
  echo "$(date +%T) the tunnel dropped, reconnecting in 5 s"; sleep 5
done
