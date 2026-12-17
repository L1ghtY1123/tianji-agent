@echo off
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy\open-browser.ps1" %*
exit /b %ERRORLEVEL%
