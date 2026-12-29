@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" realtime_perception\app.py --device 0 --source 0 --save-video --object-model coco-m --phone-verifier v1 --phone-min-conf 0.55
if errorlevel 1 pause
