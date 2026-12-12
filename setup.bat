@echo off
setlocal
cd /d "%~dp0"
call env.bat
title XAI Chest X-ray - setup
echo ============================================================
echo  Setting up in %CD%  (everything stays on this drive)
echo ============================================================

rem ---- find Python 3.12 / 3.11 / 3.13 (3.12 recommended)
set "PY="
for %%v in (3.12 3.11 3.13) do (
  if not defined PY (
    py -%%v -V >nul 2>nul && set "PY=py -%%v"
  )
)
if not defined PY (
  python -V >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo  - tick "Add python.exe to PATH"
  echo  - choose "Customize installation" and set the install folder to D:\Python312
  echo Then run setup.bat again.
  pause
  exit /b 1
)
echo Using: %PY%
%PY% -V

rem ---- virtual environment on D:
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment in .venv ...
  %PY% -m venv .venv || (echo Could not create venv & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

rem ---- PyTorch with CUDA for the RTX 2050 (about 2.5 GB download, once)
echo.
echo Installing PyTorch with GPU (CUDA) support...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo CUDA 12.8 build failed, trying CUDA 12.6 ...
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
)
if errorlevel 1 (
  echo GPU build failed, installing CPU-only PyTorch. The app still works, just slower.
  pip install torch torchvision
)

echo.
echo Installing the remaining libraries...
pip install -r requirements.txt || (echo Library install failed & pause & exit /b 1)

echo.
echo Downloading the pretrained ChestX-ray14 model (28 MB) and checking the GPU...
python check_setup.py
echo.
echo Setup finished. Start the app with run_app.bat
pause
