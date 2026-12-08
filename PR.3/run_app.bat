@echo off
title Customer Credit Risk Dashboard
cd /d "%~dp0"

echo Installing project requirements...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

echo Starting Customer Credit Risk Dashboard...
python -m streamlit run src/app.py
pause
