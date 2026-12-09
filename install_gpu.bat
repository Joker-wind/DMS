@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
python -m venv .venv
if errorlevel 1 goto fail
:install
.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(1,device='cuda:0').item())"
if errorlevel 1 goto fail
echo GPU is ready. See README.md for model weights and video testing.
pause
exit /b 0
:fail
echo GPU installation or CUDA test failed. See the error above.
pause
exit /b 1
