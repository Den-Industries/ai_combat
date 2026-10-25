#!/usr/bin/env bash
# Linux side of watch_linux.sh: one "STATE ..." line about a job. Args: log, process regex, done regex, stall minutes, baseline (-1: print the line count)
LOG="$1"; PROC="$2"; DONE="$3"; STALL="$4"; BASE="$5"
procs=$(pgrep -fc "$PROC" 2>/dev/null); procs=${procs:-0}
if [ "$BASE" = "-1" ]; then echo "BASE $(wc -l < "$LOG" 2>/dev/null || echo 0)"; exit; fi
[ -f "$LOG" ] || { echo "STATE no_log procs=$procs"; exit; }
age=$(( ( $(date +%s) - $(stat -c %Y "$LOG") ) / 60 ))
text=$(tail -n +$((BASE+1)) "$LOG" 2>/dev/null)
last=$(echo "$text" | tail -n 1 | cut -c1-100)
echo "$text" | grep -Eq "$DONE" && { echo "STATE done procs=$procs age=$age last=$last"; exit; }
if [ "$procs" -eq 0 ]; then
  echo "$text" | grep -q Traceback && { echo "STATE crashed procs=0 age=$age last=$last"; exit; }
  echo "STATE dead procs=0 age=$age last=$last"; exit
fi
[ "$age" -ge "$STALL" ] && { echo "STATE stalled procs=$procs age=$age last=$last"; exit; }
echo "STATE ok procs=$procs age=$age last=$last"
