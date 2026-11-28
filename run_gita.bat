@echo off
title GITA - Guided Intelligence Through Ancient Wisdom
cd /d "%~dp0"
echo ============================================================
echo   GITA - Ancient Wisdom. Modern Understanding.
echo ============================================================
echo.
echo [Step 1 of 3] Installing the required packages...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: Package installation failed.
    echo Check your internet connection and run this file again.
    pause
    exit /b 1
)
echo.
echo [Step 2 of 3] Preparing the AI model BEFORE the app opens...
echo               First time only: a one-time download of about 250 MB.
python scripts\prepare_model.py
echo.
echo [Step 3 of 3] Starting GITA - your browser will open automatically.
echo               Keep this window open while you use the app.
echo               To stop the app: press Ctrl+C here, or close this window.
echo.
python -m streamlit run app.py
echo.
echo GITA has stopped.
pause
