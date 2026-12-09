@echo off
setlocal
set "PERCEPTION_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PERCEPTION_PYTHON%" set "PERCEPTION_PYTHON=python"
"%PERCEPTION_PYTHON%" "%~dp0app.py" --source 0 %*
if errorlevel 1 pause
