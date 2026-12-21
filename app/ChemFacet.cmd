@echo off
setlocal
if not defined CHEMFACET_PYTHON if exist "%~dp0..\.venv\Scripts\python.exe" set "CHEMFACET_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not defined CHEMFACET_PYTHON set "CHEMFACET_PYTHON=python"
if /i "%~1"=="--no-browser" (
  "%CHEMFACET_PYTHON%" -B -X utf8 "%~dp0serve.py"
) else (
  "%CHEMFACET_PYTHON%" -B -X utf8 "%~dp0serve.py" --open
)
if errorlevel 1 (
  echo Check the Python environment and model files in app\README.md.
  pause
  exit /b 1
)
exit /b 0
