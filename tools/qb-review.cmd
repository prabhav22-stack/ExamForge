@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "engine=python.exe"
if exist ".venv\Scripts\python.exe" set "engine=.venv\Scripts\python.exe"
if exist ".venv-content\Scripts\python.exe" set "engine=.venv-content\Scripts\python.exe"
if defined EXAMFORGE_PYTHON set "engine=%EXAMFORGE_PYTHON%"
if "%~1"=="" goto status
"%engine%" -m tools.qb_review %*
goto done
:status
"%engine%" -m tools.qb_review status
:done
set "result=%errorlevel%"
popd
exit /b %result%
