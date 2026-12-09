@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (python -m venv .venv) else (py -3.12 -m venv .venv)
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Installation complete. Drag a video onto benchmark_video.bat.
pause
exit /b 0
:fail
echo Installation failed. Install Python 3.12 x64 and check your internet connection.
pause
exit /b 1
