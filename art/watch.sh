#!/usr/bin/env bash
# Watches a job on the 3090 server and ENDS as soon as there is something to know (done, crashed, process gone, log stalled, server unreachable),
# so that a background run of it wakes the caller at once instead of leaving it waiting for a job that has already died.
#     bash art/watch.sh <name> <process regex> <log path on the server> <done regex> [stall minutes=30] [poll seconds=60]
#     bash art/watch.sh sprites "art_gen.py" 'D:\ai_combat\logs\art_bots.log' 'BOTS_DONE' 40
# Exit text: "<name>: done|crashed|dead|stalled|unreachable ..." plus the last log line.
S=/c/Windows/System32/OpenSSH; SRV=ssh@192.168.0.101
NAME="$1"; PROC="$2"; LOG="$3"; DONE="$4"; STALL="${5:-30}"; POLL="${6:-60}"
HERE="$(cd "$(dirname "$0")" && pwd)"
$S/scp.exe -q -o BatchMode=yes -o ConnectTimeout=15 "$HERE/watch_check.ps1" $SRV:D:/ai_combat/watch_check.ps1 || { echo "$NAME: unreachable (cannot upload the checker)"; exit 1; }
BASE=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=15 $SRV "powershell -NoProfile -ExecutionPolicy Bypass -File D:\ai_combat\watch_check.ps1 -Proc x -Log \"$LOG\" -Done x -Stall 1 -Baseline -1" 2>/dev/null | tr -d '\r' | awk '/^BASE/{print $2}')
BASE=${BASE:-0}
bad=0; nolog=0
while true; do
  out=$($S/ssh.exe -o BatchMode=yes -o ConnectTimeout=15 $SRV "powershell -NoProfile -ExecutionPolicy Bypass -File D:\ai_combat\watch_check.ps1 -Proc \"$PROC\" -Log \"$LOG\" -Done \"$DONE\" -Stall $STALL -Baseline $BASE" 2>/dev/null | tr -d '\r' | grep -a "^STATE")
  if [ -z "$out" ]; then
    bad=$((bad+1)); [ $bad -ge 3 ] && { echo "$NAME: unreachable (3 failed checks in a row)"; exit 1; }
  else
    bad=0
    state=$(echo "$out" | awk '{print $2}')
    if [ "$state" = "no_log" ]; then   # the job may not have started to write yet (copying, loading): only 6 polls in a row end the watch
        nolog=$((nolog+1)); [ $nolog -ge 6 ] && { echo "$NAME: $out"; exit 0; }
    else
        nolog=0
        [ "$state" != "ok" ] && { echo "$NAME: $out"; exit 0; }
    fi
  fi
  sleep "$POLL"
done
