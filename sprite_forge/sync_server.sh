#!/usr/bin/env bash
# Copies the code of sprite_forge to the 3090 server (and, with a slug, the inputs of one character: plan, reference, photos):
#     ./sync_server.sh                 # the *.py files, run_script.cmd, remote_run.sh
#     ./sync_server.sh kirk_sdxl11     # + characters/kirk_sdxl11 (without frames and labs)
# The Windows OpenSSH is used: the ssh of Git Bash does not know the host key.
SSH=/c/Windows/System32/OpenSSH
SERVER="${SERVER:-ssh@192.168.0.101}"
DEST="D:/ai_combat/sprite_forge"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
$SSH/scp.exe -q -o BatchMode=yes *.py run_script.cmd "$SERVER:$DEST/" || exit 1
if [ -n "$1" ]; then
  SLUG="$1"
  $SSH/ssh.exe -o BatchMode=yes "$SERVER" "mkdir D:\ai_combat\sprite_forge\characters\$SLUG" 2>/dev/null
  for f in plan.json reference.png reference_rgba.png; do
    [ -f "characters/$SLUG/$f" ] && $SSH/scp.exe -q -o BatchMode=yes "characters/$SLUG/$f" "$SERVER:$DEST/characters/$SLUG/"
  done
  for d in references faces voice meme sounds; do
    [ -d "characters/$SLUG/$d" ] && $SSH/scp.exe -q -r -o BatchMode=yes "characters/$SLUG/$d" "$SERVER:$DEST/characters/$SLUG/"
  done
fi
echo synced
