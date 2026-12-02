@echo off
rem One-time setup: installs TensorFlow/Keras into Python 3.7 (needs internet, ~600 MB).
cd /d "%~dp0"

set "PY37="
for /f "delims=" %%i in ('py -3.7 -c "import sys;print(sys.executable)" 2^>nul') do set "PY37=%%i"
if not defined PY37 for /f "delims=" %%i in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY37=%%i"
if not defined PY37 goto nopython
"%PY37%" -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,7) else 1)" >nul 2>&1
if errorlevel 1 goto nopython

echo Using %PY37%
"%PY37%" -m pip install --upgrade pip
"%PY37%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Done. You can now double-click Start.bat
pause
exit /b 0

:nopython
echo Python 3.7 (64-bit) was not found.
echo Install it from https://www.python.org/downloads/release/python-379/
echo (choose "Windows x86-64 executable installer"), then run this file again.
pause
exit /b 1

:failed
echo.
echo Installation failed - see the messages above.
pause
exit /b 1
