@echo off
cd /d "%~dp0"
title Canh bao va cham som
if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Chua cai dat. Hay bam dup setup.bat truoc, xong roi moi chay run.bat.
  echo.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m app %*
if errorlevel 1 pause
