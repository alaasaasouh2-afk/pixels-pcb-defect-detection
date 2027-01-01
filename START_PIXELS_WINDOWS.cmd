@echo off
setlocal
cd /d "%~dp0"
title Pixels PCB Inspector
echo Pixels PCB Inspector - Phase III
echo.
if exist ".venv\Scripts\python.exe" goto ENV_READY
where py >nul 2>nul
if errorlevel 1 goto NO_PY
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  py -3.12 -m venv .venv
  if errorlevel 1 goto ERROR
  goto ENV_READY
)
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  py -3.11 -m venv .venv
  if errorlevel 1 goto ERROR
  goto ENV_READY
)
goto NO_PY
:ENV_READY
if exist ".venv\pixels_frontend_installed" goto LAUNCH
echo Installing CPU packages. This may take several minutes.
".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto ERROR
".venv\Scripts\python.exe" -m pip install -r requirements-frontend.txt
if errorlevel 1 goto ERROR
".venv\Scripts\python.exe" -c "import torch, ultralytics, streamlit"
if errorlevel 1 goto ERROR
echo installed>".venv\pixels_frontend_installed"
:LAUNCH
echo Opening the app at http://localhost:8501
echo Press Ctrl+C to stop the local server.
".venv\Scripts\python.exe" -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 goto ERROR
goto END
:NO_PY
echo Python 3.12 or 3.11 with the Windows py launcher is required.
echo Run py -0p in Command Prompt to check installed Python versions.
pause
exit /b 1
:ERROR
echo.
echo Installation or launch did not complete. Review the error output above for troubleshooting.
pause
exit /b 1
:END
endlocal
