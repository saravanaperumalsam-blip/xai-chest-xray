@echo off
rem Keeps every cache, download and temp file inside this project folder on D:
rem and limits CPU use so the laptop stays responsive. Called by the other .bat files.
set "PROJ=%~dp0"
set "PROJ=%PROJ:~0,-1%"
if not exist "%PROJ%\cache\tmp" mkdir "%PROJ%\cache\tmp"
set "PIP_CACHE_DIR=%PROJ%\cache\pip"
set "TORCH_HOME=%PROJ%\cache\torch"
set "HF_HOME=%PROJ%\cache\hf"
set "XDG_CACHE_HOME=%PROJ%\cache"
set "MPLCONFIGDIR=%PROJ%\cache\matplotlib"
set "TEMP=%PROJ%\cache\tmp"
set "TMP=%PROJ%\cache\tmp"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
rem 4 of 12 CPU threads; raise to 8 if you want faster CPU work
set "CPU_THREADS=4"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
rem fewer LIME samples = faster; 300 is a good balance on an RTX 2050
set "LIME_SAMPLES=300"
