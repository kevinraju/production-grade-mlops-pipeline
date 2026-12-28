@echo off
set "PROJECT_ROOT=%~dp0..\.."

cd /d "%PROJECT_ROOT%" || exit /b 1

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%PROJECT_ROOT%\scripts\automation\run_monitoring_job.ps1" -JobName production_drift -PythonModule scripts.run_production_drift_report

exit /b %ERRORLEVEL%
