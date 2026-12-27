@echo off
rem VoxCraft ASR server one-click starter (Windows).
rem
rem ASCII only on purpose: cmd.exe reads .bat files in the system codepage
rem (cp932 on Japanese Windows), so UTF-8 comments corrupt the parsing.
rem Japanese docs live in README.md instead.
rem
rem Double-click this file to start the server in the background.
rem It delegates to control.ps1, which verifies the listening port and the
rem uvicorn command line before touching anything, so double-clicking twice
rem is safe (the second run just reports "already running").
rem Settings come from environment variables (see config.py); use setx to
rem make them apply at logon, e.g.  setx VOXCRAFT_MODEL v3-turbo
rem
rem To stop the server:  powershell -ExecutionPolicy Bypass -File control.ps1 stop
rem Do NOT stop while a transcription is recording (see README.md).

setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0control.ps1" start
if errorlevel 1 (
    echo.
    echo [VoxCraft] start failed. See the message above.
    echo [VoxCraft] Common causes: missing .venv dependencies, broken config,
    echo [VoxCraft] or another program already using the port. Details: server.log
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0control.ps1" status
echo.
echo [VoxCraft] done. You can close this window. The server keeps running.
echo [VoxCraft] Check http://localhost:8760/health if Obsidian cannot connect.
pause
