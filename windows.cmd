@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if exist ".runtime\node\node.exe" set "PATH=%CD%\.runtime\node;%PATH%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\windows.py %*
) else if exist ".runtime\python\python.exe" (
    ".runtime\python\python.exe" scripts\windows.py %*
) else (
    where py.exe >nul 2>&1
    if errorlevel 1 (
        python scripts\windows.py %*
    ) else (
        py -3.12 scripts\windows.py %*
    )
)
if errorlevel 1 (
    echo Check the output above. For first use, run windows.cmd install
    if "%~1"=="" pause
    exit /b 1
)
