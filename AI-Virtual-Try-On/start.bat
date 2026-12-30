@echo off
setlocal enabledelayedexpansion
title AI Virtual Try-On Launcher

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

if exist "C:\Program Files\nodejs" set "PATH=C:\Program Files\nodejs;%PATH%"
set "NODE_EXE=node"
if exist "C:\Program Files\nodejs\node.exe" set "NODE_EXE=C:\Program Files\nodejs\node.exe"
set "NPM_CMD=npm"
if exist "C:\Program Files\nodejs\npm.cmd" set "NPM_CMD=C:\Program Files\nodejs\npm.cmd"

set "PYTHON_VENV=%ROOT_DIR%\backend-python\venv\Scripts\python.exe"
if not exist "%PYTHON_VENV%" (
    echo [ERROR] Python venv not found at %PYTHON_VENV%
    echo Run setup first. See documentation\INSTALLATION.md
    pause
    exit /b 1
)

echo ==================================================
echo Starting AI Virtual Try-On Local Services...
echo ==================================================

echo [1/3] Starting Python FastAPI AI Backend (port 8000)...
start "TryOn Python AI" cmd /k "cd /d "%ROOT_DIR%\backend-python" && "%PYTHON_VENV%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo [2/3] Starting Node.js Express Backend (port 4000)...
start "TryOn Node Backend" cmd /k "cd /d "%ROOT_DIR%\backend-node" && "%NODE_EXE%" src/index.js"

echo [3/3] Starting React Vite Frontend (port 5173)...
start "TryOn React Frontend" cmd /k "cd /d "%ROOT_DIR%\frontend" && "%NPM_CMD%" run dev"

echo.
echo Checking service health...
powershell -NoProfile -Command ^
  "$okPy=$false; $okNode=$false; $okUi=$false; " ^
  "for ($i=0; $i -lt 30; $i++) { " ^
  "  if (-not $okPy) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if ($r.status -eq 'ok') { $okPy=$true; Write-Host 'Python AI Backend: OK' } } catch {} } " ^
  "  if (-not $okNode) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:4000/health' -TimeoutSec 2; if ($r.status -eq 'ok') { $okNode=$true; Write-Host 'Node.js Backend: OK' } } catch {} } " ^
  "  if (-not $okUi) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:5173' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { $okUi=$true; Write-Host 'React Frontend: OK' } } catch {} } " ^
  "  if ($okPy -and $okNode -and $okUi) { break } " ^
  "  Start-Sleep -Seconds 1 " ^
  "}"

echo.
echo Opening http://127.0.0.1:5173 in your browser...
start "" "http://127.0.0.1:5173"
echo All services launched. Keep the 3 service windows open while using the app.
endlocal
