@echo off
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\venvs\awps\Scripts\python.exe"
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
"%PY%" "%~dp0app.py" %*
pause
