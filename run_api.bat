@echo off
cd /d "%~dp0"
call env.bat
if not exist ".venv\Scripts\activate.bat" (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
title XAI Chest X-ray - API (close this window to stop)
echo API docs: http://localhost:8000/docs  -  close this window to stop.
start "" http://localhost:8000/docs
uvicorn api:app --host 127.0.0.1 --port 8000
