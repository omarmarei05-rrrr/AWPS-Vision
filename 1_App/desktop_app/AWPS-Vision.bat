@echo off
rem Opens the AWPS-Vision window. It uses the Python environment of ..\live_app.
set "PY=%~dp0..\live_app\.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\venvs\awps\Scripts\pythonw.exe"
if not exist "%PY%" (echo Run setup.bat in the live_app folder first. & pause & exit /b 1)
start "" "%PY%" "%~dp0gui.py"
