@echo off
rem AstraDefend одной командой: двойной клик или  run_all.cmd -Stage 2
rem обходит запрет запуска .ps1-скриптов (ExecutionPolicy) только для этого запуска
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
pause
