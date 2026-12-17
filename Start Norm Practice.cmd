@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if not exist "practice\.local\test311\Scripts\python.exe" (
    echo Run npm run practice:setup in this folder first.
    pause
    popd
    exit /b 1
)
"practice\.local\test311\Scripts\python.exe" -u "practice\start.py"
set "result=%errorlevel%"
if not "%result%"=="0" pause
popd
exit /b %result%
