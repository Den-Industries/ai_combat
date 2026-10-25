@echo off
rem Starts the local SearXNG (the web image search of sprite_forge) on http://127.0.0.1:8888
cd /d D:\Projects\ai_combat\searxng_app
set SEARXNG_SETTINGS_PATH=D:\Projects\ai_combat\searxng_cfg\settings.yml
D:\Projects\ai_combat\searxng_env\Scripts\waitress-serve.exe --listen=127.0.0.1:8888 searx.webapp:app
