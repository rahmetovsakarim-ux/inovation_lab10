@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================
echo   QADAM AI - setup
echo ==========================================

py -3.11 --version >nul 2>&1
if not errorlevel 1 goto have_python

echo [1/4] Python 3.11 not found. Installing with winget...
winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
py -3.11 --version >nul 2>&1
if not errorlevel 1 goto have_python
echo.
echo Python could not be installed automatically.
echo Opening the installer link. Tick "Add python.exe to PATH", install, then run setup.bat again.
start "" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
pause
exit /b 1

:have_python
echo [1/4] Python 3.11 OK
if exist venv\Scripts\python.exe goto have_venv
echo [2/4] Creating virtual environment venv ...
py -3.11 -m venv venv
:have_venv
echo [2/4] venv OK

echo [3/4] Installing libraries - this can take 5-15 minutes...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo pip install failed. Check your internet connection and run setup.bat again.
  pause
  exit /b 1
)

echo [4/4] Downloading Noto Sans Old Turkic font - OFL 1.1 ...
set FONTDIR=backend\datasets\orkhon\raw\fonts
if exist "%FONTDIR%\NotoSansOldTurkic-Regular.ttf" goto font_ok
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/google/fonts/raw/main/ofl/notosansoldturkic/NotoSansOldTurkic-Regular.ttf' -OutFile '%FONTDIR%\NotoSansOldTurkic-Regular.ttf'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/google/fonts/raw/main/ofl/notosansoldturkic/OFL.txt' -OutFile '%FONTDIR%\OFL.txt' } catch { exit 1 }"
if errorlevel 1 (
  echo Font download failed. Download manually: https://fonts.google.com/noto/specimen/Noto+Sans+Old+Turkic
  echo and put the .ttf file into %FONTDIR%
)
:font_ok

echo.
venv\Scripts\python.exe scripts\check_env.py
echo.
echo Next: download the Kaggle dataset and run make_subset.py - see README.md
pause
