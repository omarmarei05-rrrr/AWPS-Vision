@echo off
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\venvs\awps\Scripts\python.exe"
if not exist "%PY%" (echo Run setup.bat first. & pause & exit /b 1)
echo Reading every photo in the photos folder. Please wait, about 1 minute per photo...
"%PY%" "%~dp0app.py" --image "%~dp0photos"
start "" "%~dp0output"
pause
