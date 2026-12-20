@echo off
rem Builds dist\AI_Combat.zip: the folder to give to a friend (install.bat inside downloads the rest)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\make_package.ps1"
pause
