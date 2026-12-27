@echo off
cd /d "%~dp0"
title Cai dat - Canh bao va cham som
set "PY="
py -3.12 -c "import struct,sys; sys.exit(struct.calcsize('P') != 8)" >nul 2>nul && set "PY=py -3.12"
if not defined PY python -c "import struct,sys; sys.exit(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8)" >nul 2>nul && set "PY=python"
if not defined PY (
  echo.
  echo Chua co Python 3.12 ban 64-bit. Cach cai:
  echo   1. Mo https://www.python.org/downloads/release/python-31210/
  echo   2. Tai "Windows installer (64-bit)". Khi cai nho tich "Add python.exe to PATH".
  echo   3. Bam dup lai setup.bat.
  echo.
  pause
  exit /b 1
)
%PY% -X utf8 scripts\setup_env.py
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
