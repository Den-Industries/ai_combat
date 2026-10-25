#!/usr/bin/env bash
# The same watchdog as watch.sh for a LINUX host (the second 3090). Ends as soon as there is something to know.
#     bash art/watch_linux.sh <name> <ssh host> <process regex> <log path> <done regex> [stall minutes=30] [poll seconds=60]
S=/c/Windows/System32/OpenSSH
NAME="$1"; HOST="$2"; PROC="$3"; LOG="$4"; DONE="$5"; STALL="${6:-30}"; POLL="${7:-60}"
$S/scp.exe -q -o BatchMode=yes "$(cd "$(dirname "$0")" && pwd)/watch_check.sh" "$HOST:ai_combat_work/watch_check.sh" || { echo "$NAME: unreachable (cannot upload the checker)"; exit 1; }
R="bash ./ai_combat_work/watch_check.sh"
BASE=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$R \"$LOG\" \"$PROC\" \"$DONE\" $STALL -1" 2>/dev/null | awk '/^BASE/{print $2}')
BASE=${BASE:-0}; bad=0; nolog=0
while true; do
  out=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$R \"$LOG\" \"$PROC\" \"$DONE\" $STALL $BASE" 2>/dev/null | grep -a "^STATE")
  if [ -z "$out" ]; then bad=$((bad+1)); [ $bad -ge 3 ] && { echo "$NAME: unreachable (3 failed checks in a row)"; exit 1; }
  else
    bad=0; state=$(echo "$out" | awk '{print $2}')
    if [ "$state" = "no_log" ]; then nolog=$((nolog+1)); [ $nolog -ge 6 ] && { echo "$NAME: $out"; exit 0; }
    else nolog=0; [ "$state" != "ok" ] && { echo "$NAME: $out"; exit 0; }; fi
  fi
  sleep "$POLL"
done
