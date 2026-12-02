@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\.venv\Lib\site-packages;%CD%"
"%CD%\.python\cpython-3.12.13-windows-x86_64-none\python.exe" "%CD%\app.py"
if errorlevel 1 (
  echo.
  echo The demo stopped with an error. Keep this window open to read the message.
  pause
)
endlocal
