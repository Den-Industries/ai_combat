@echo off
rem Starts the local SearXNG (the web image search of sprite_forge) on http://127.0.0.1:8888
rem searxng_py: the embeddable Python install.bat makes; searxng_env: the venv of the dev machine
set "SEARXNG_SETTINGS_PATH=%~dp0searxng_cfg\settings.yml"
cd /d "%~dp0searxng_app"
if exist "%~dp0searxng_py\python.exe" (
  "%~dp0searxng_py\python.exe" -m waitress --listen=127.0.0.1:8888 searx.webapp:app
) else (
  "%~dp0searxng_env\Scripts\waitress-serve.exe" --listen=127.0.0.1:8888 searx.webapp:app
)
