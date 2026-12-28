@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Play Rocket League with Norm
pushd "%~dp0practice" || exit /b 1
set "python=.local\test311\Scripts\python.exe"
if not exist "%python%" (
    echo Missing the practice environment. Run npm run practice:setup first.
    goto failed
)
if /i "%~1"=="--check" (
    "%python%" -B play_match.py check
    if errorlevel 1 goto checkfailed
    goto done
)
if /i "%~1"=="--stop" (
    "%python%" -B play_match.py stop
    if errorlevel 1 goto failed
    goto done
)
"%python%" -B play_match.py check
if errorlevel 1 goto failed
tasklist /FI "IMAGENAME eq steam.exe" /NH | findstr /I /L /C:"steam.exe" >nul
if errorlevel 1 (
    echo Opening Steam. Sign in if prompted.
    start "" "steam://open/main"
    powershell.exe -NoProfile -NonInteractive -Command "$until=(Get-Date).AddMinutes(2); while((Get-Date) -lt $until) { if (Get-Process -Name steam,steamwebhelper -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq 'Steam' }) { Start-Sleep -Seconds 2; exit 0 }; Start-Sleep -Seconds 1 }; exit 1"
    if errorlevel 1 (
        echo Finish signing in to Steam and try again.
        goto failed
    )
)
echo Opening Rocket League for offline play. Host LAN Soccar with bots off and pick a team.
"%python%" -u -B play_match.py start
if errorlevel 1 goto failed
:done
popd
exit /b 0
:failed
pause
:checkfailed
popd
exit /b 1
