@echo off
chcp 65001 >nul
rem AI Combat: установка (можно запускать повторно, скачанное не пропадёт)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install.ps1" %*
echo.
pause
