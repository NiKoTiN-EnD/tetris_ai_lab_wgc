@echo off
setlocal
py -3.11 -m venv .venv
if errorlevel 1 (
  echo Failed to create Python 3.11 virtual environment.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-online.txt
if errorlevel 1 (
  echo Dependency installation failed.
  pause
  exit /b 1
)
echo.
echo Setup complete. Next: calibrate_screen.bat
pause
