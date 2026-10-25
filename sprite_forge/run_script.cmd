@echo off
rem  run_script.cmd <script.py> <args...>   runs a script of sprite_forge on the server and writes its output to logs\<script>.log
rem  (the arguments are passed as typed: cmd splits %2 %3 ... at every comma, so "E1,E2,E3" would arrive as "E1" only)
set "SPRITE_COMFY_DIR=D:/ai_combat/ComfyUI_windows_portable"
set "SPRITE_PYTHON=D:/ai_combat/ComfyUI_windows_portable/python_embeded/python.exe"
if not defined SPRITE_COMFY_FLAGS set "SPRITE_COMFY_FLAGS=--windows-standalone-build --highvram"
set "PYTHONIOENCODING=utf-8"
if not exist D:\ai_combat\logs mkdir D:\ai_combat\logs
cd /d D:\ai_combat\sprite_forge
for /f "tokens=1,* delims= " %%a in ("%*") do (
  set "SCRIPT=%%a"
  set "REST=%%b"
)
D:\ai_combat\ComfyUI_windows_portable\python_embeded\python.exe -u %SCRIPT% %REST% 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath D:\ai_combat\logs\%SCRIPT%.log -Append"
