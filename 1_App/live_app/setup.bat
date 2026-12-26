@echo off
rem Makes the two Python environments of this app (needs Python 3.11 and internet, once).
cd /d "%~dp0"
py -3.11 -m venv .venv || goto fail
.venv\Scripts\python -m pip install -r requirements_app.txt || goto fail
py -3.11 -m venv .venv_ocr || goto fail
.venv_ocr\Scripts\python -m pip install -r requirements_ocr.txt || goto fail
echo Done. Now double-click run_photos.bat or run_live.bat
pause
exit /b 0
:fail
echo Setup stopped, see the message above.
pause
exit /b 1
