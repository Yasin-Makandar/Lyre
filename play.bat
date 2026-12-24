@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m lyre %*
if errorlevel 1 pause
