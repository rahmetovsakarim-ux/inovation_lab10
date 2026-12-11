@echo off
chcp 65001 >nul
cd /d "%~dp0"
title QADAM AI

if not exist venv\Scripts\python.exe (
  echo [QATE] venv tabylmady. Aldymen setup.bat iske qosynyz.
  pause
  exit /b 1
)
if not exist frontend\node_modules (
  echo [1/3] Frontend kitaphanalaryn ornatu ^(bir ret^)...
  pushd frontend
  call npm install --no-audit --no-fund
  popd
)

rem TensorFlow-ga tek 2 thread - noutbuk qyzyp ketpeui ushin
set QADAM_TF_THREADS=2
set TF_CPP_MIN_LOG_LEVEL=2

echo [2/3] Backend iske qosyluda: http://127.0.0.1:8000
start "QADAM backend" cmd /k venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

echo [3/3] Frontend iske qosyluda: http://localhost:5173
start "QADAM frontend" cmd /k "cd /d frontend && npm run dev"

timeout /t 6 /nobreak >nul
start "" http://localhost:5173

echo.
echo Sait ashyldy: http://localhost:5173
echo Toqtatu ushin "QADAM backend" jane "QADAM frontend" terezelerin jabynyz.
echo.
pause
