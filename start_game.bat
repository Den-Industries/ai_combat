@echo off
setlocal enabledelayedexpansion

set ROOT=D:\Projects\ai_combat
set COMFY_DIR=%ROOT%\ComfyUI_windows_portable
set GAME_DIR=%ROOT%\sprite_forge
set PY=%COMFY_DIR%\python_embeded\python.exe
set ZPY=%ROOT%\zenv\Scripts\python.exe

echo === ComfyUI ===
curl -s -m 2 http://127.0.0.1:8188/system_stats >nul 2>&1
if errorlevel 1 (
    echo Starting ComfyUI...
    start "ComfyUI" /D "%COMFY_DIR%" /min "%ZPY%" -s ComfyUI\main.py --disable-pinned-memory
) else (
    echo Already running.
)

echo === Ollama ===
curl -s -m 2 http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo Starting Ollama...
    start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
) else (
    echo Already running.
)

echo.
echo Waiting for ComfyUI to finish loading (up to ~60s)...
set /a tries=0
:wait_comfy
curl -s -m 2 http://127.0.0.1:8188/system_stats >nul 2>&1
if not errorlevel 1 goto comfy_ready
set /a tries+=1
if !tries! GEQ 30 (
    echo   WARNING: ComfyUI still not responding - continuing anyway, it may still be starting.
    goto comfy_ready
)
timeout /t 2 >nul
goto wait_comfy
:comfy_ready
echo   ComfyUI ready.

echo Waiting for Ollama (up to ~30s)...
set /a tries=0
:wait_ollama
curl -s -m 2 http://127.0.0.1:11434/api/tags >nul 2>&1
if not errorlevel 1 goto ollama_ready
set /a tries+=1
if !tries! GEQ 15 (
    echo   WARNING: Ollama still not responding - continuing anyway.
    goto ollama_ready
)
timeout /t 2 >nul
goto wait_ollama
:ollama_ready
echo   Ollama ready.

echo.
echo === Launching game ===
cd /d "%GAME_DIR%"
"%PY%" fighting_game.py

echo.
echo Game window closed.
pause
