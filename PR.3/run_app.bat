@echo off
title Customer Credit Risk Dashboard

cd /d "%~dp0"

echo =====================================
echo   Customer Credit Risk Dashboard
echo =====================================

echo.
echo Installing requirements...
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo Installation failed!
    pause
    exit /b 1
)

echo.
echo Starting Streamlit...
python -m streamlit run src/app.py

pause