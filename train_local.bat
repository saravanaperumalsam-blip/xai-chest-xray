@echo off
rem Local training sized for the RTX 2050 (4 GB). Put the NIH ChestX-ray14 dataset in data\nih first
rem (Data_Entry_2017.csv, train_val_list.txt, test_list.txt and the images_001 ... images_012 folders).
rem Default: a 20,000-image subset of DenseNet-121, 4 epochs (a few hours). Ctrl+C is safe; run again to resume.
rem For the full paper results, use train_kaggle.ipynb on Kaggle's free GPU instead.
cd /d "%~dp0"
call env.bat
call .venv\Scripts\activate.bat
title XAI Chest X-ray - training
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=densenet121"
python train.py --data "%PROJ%\data\nih" --arch %ARCH% --max-images 20000 --epochs 4 --batch 16 --accum 2 --workers 2 --resume
pause
