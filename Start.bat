@echo off
rem Starts the eye tracker. Double-click me.
cd /d "%~dp0app"

rem The gaze network runs in Python 3.7 (through Keras.NET). Find it without touching your global PATH.
set "PY37="
for /f "delims=" %%i in ('py -3.7 -c "import sys;print(sys.prefix)" 2^>nul') do set "PY37=%%i"
if not defined PY37 for /f "delims=" %%i in ('python -c "import sys;print(sys.prefix)" 2^>nul') do set "PY37=%%i"
if not defined PY37 goto nopython
"%PY37%\python.exe" -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,7) else 1)" >nul 2>&1
if errorlevel 1 goto nopython

"%PY37%\python.exe" -m pip show tensorflow >nul 2>&1
if errorlevel 1 goto notf

set "PYTHONHOME=%PY37%"
set "PATH=%PY37%;%PY37%\Scripts;%PATH%"
set "TF_CPP_MIN_LOG_LEVEL=2"
start "" "%~dp0app\HeadPoseLiveDemo.exe"
exit /b 0

:nopython
echo Python 3.7 (64-bit) was not found.
echo Install it once from https://www.python.org/downloads/release/python-379/
echo then double-click setup_python.bat.  (Details: README.md)
pause
exit /b 1

:notf
echo TensorFlow is not installed for Python 3.7 yet.
echo Double-click setup_python.bat once (it needs internet), then start again.
pause
exit /b 1
