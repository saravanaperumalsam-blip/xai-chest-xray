@echo off
cd /d "%~dp0"
call env.bat
if not exist ".venv\Scripts\activate.bat" (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
title XAI Chest X-ray - web app (close this window to stop)
echo Opening http://localhost:8501  -  close this window to stop the app.
start "" http://localhost:8501
streamlit run app.py --server.port 8501 --server.headless true
