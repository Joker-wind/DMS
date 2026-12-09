@echo off

setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto missing

set "VIDEO=%~1"

if not defined VIDEO set /p "VIDEO=Video path: "

set "VIDEO=%VIDEO:"=%"

.venv\Scripts\python.exe realtime_perception\benchmark_video.py "%VIDEO%" --device cpu --mode parallel --threads 4

if errorlevel 1 echo Benchmark failed. See the message above.

pause

exit /b

:missing

echo Run install_cpu.bat first.

pause

