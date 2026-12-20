@echo off
chcp 65001 >nul
rem AI Combat: запуск игры
cd /d "%~dp0sprite_forge"
set PY=%~dp0ComfyUI_windows_portable\python_embeded\python.exe
if not exist "%PY%" (
  echo Игра ещё не установлена: сначала запусти install.bat
  pause
  exit /b 1
)
"%PY%" game.py
if errorlevel 1 pause
