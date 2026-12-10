@echo off
setlocal
cd /d "%~dp0"
echo Opening ExamForge with separate local practice history (scratch\preview).
echo Keep this window open while studying. Press Ctrl+C to stop.
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8589 --server.headless=false --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false -- --preview
if errorlevel 1 pause
