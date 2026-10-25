#!/usr/bin/env bash
# Starts a script of sprite_forge on the 3090 server so that it outlives this ssh session (and the network):
#     ./remote_run.sh lab_moves.py kirk_sdxl8 E1,E2,E3
#     COMFY_FLAGS="--windows-standalone-build --fp8_e4m3fn-unet" ./remote_run.sh forge.py ...   (other flags of the ComfyUI it starts)
# The server runs it through run_script.cmd (output in D:\ai_combat\logs\<script>.log) as a process of its own (wmic), the way the
# dashboard is started. The code on the server is synced by the caller (scp), this only starts and checks.
SSH=/c/Windows/System32/OpenSSH   # the ssh of Git Bash does not know the host key
SERVER="${SERVER:-ssh@192.168.0.101}"
OPTS="-o BatchMode=yes -o ConnectTimeout=15"
SCRIPT="$1"
[ -z "$SCRIPT" ] && { echo "usage: remote_run.sh <script.py> [args...]"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
$SSH/scp.exe -q $OPTS "$HERE/run_script.cmd" "$SERVER:D:/ai_combat/sprite_forge/run_script.cmd" || exit 1
TMP="$(mktemp)"
{ printf '@echo off\r\n'
  [ -n "$COMFY_FLAGS" ] && printf 'set "SPRITE_COMFY_FLAGS=%s"\r\n' "$COMFY_FLAGS"
  printf 'call D:\\ai_combat\\sprite_forge\\run_script.cmd %s\r\n' "$*"; } > "$TMP"
$SSH/scp.exe -q $OPTS "$TMP" "$SERVER:D:/ai_combat/run_${SCRIPT%.py}.cmd" || exit 1
rm -f "$TMP"
$SSH/ssh.exe $OPTS "$SERVER" "wmic process call create \"cmd /c D:\\ai_combat\\run_${SCRIPT%.py}.cmd\"" 2>&1 | grep -a -E "ReturnValue|ProcessId|rror"
sleep 8
$SSH/ssh.exe $OPTS "$SERVER" "powershell -NoProfile -Command \"(Get-CimInstance Win32_Process | Where-Object { \$_.Name -match 'python' -and \$_.CommandLine -match '${SCRIPT}' } | Measure-Object).Count\"" 2>/dev/null | tr -d '\r\n '
echo " process(es) of $SCRIPT running"
