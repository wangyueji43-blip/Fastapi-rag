@echo off
cd /d "%~dp0"
".venv-win\Scripts\python.exe" serve_local.py --shared-model
if errorlevel 1 pause
