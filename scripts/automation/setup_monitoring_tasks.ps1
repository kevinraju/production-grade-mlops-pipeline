
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

$RunnerPath = Join-Path $PSScriptRoot "run_monitoring_job.ps1"

if (-not (Test-Path $RunnerPath)) {
    throw "Monitoring runner not found: $RunnerPath"
}

$PowerShellPath = Join-Path $PSHOME "powershell.exe"

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

# Hourly monitoring summary

$MonitoringAction = New-ScheduledTaskAction `
    -Execute $PowerShellPath `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$RunnerPath`" -JobName monitoring_summary -PythonModule scripts.run_monitoring_report" `
    -WorkingDirectory $ProjectRoot

$MonitoringTrigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).Date.AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Hours 1) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

Register-ScheduledTask `
    -TaskName "TelecomChurn-Monitoring-Summary" `
    -Action $MonitoringAction `
    -Trigger $MonitoringTrigger `
    -Settings $Settings `
    -Description "Generates hourly telecom churn monitoring summaries with execution logs." `
    -Force

Write-Host "Monitoring summary task updated."

# Production drift report — every 6 hours

$DriftAction = New-ScheduledTaskAction `
    -Execute $PowerShellPath `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$RunnerPath`" -JobName production_drift -PythonModule scripts.run_production_drift_report" `
    -WorkingDirectory $ProjectRoot

$DriftTrigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).Date.AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Hours 6) `
    -RepetitionDuration (New-TimeSpan -Days 3650)

Register-ScheduledTask `
    -TaskName "TelecomChurn-Production-Drift" `
    -Action $DriftAction `
    -Trigger $DriftTrigger `
    -Settings $Settings `
    -Description "Generates six-hourly production data drift reports with execution logs." `
    -Force

Write-Host "Production drift task updated."
Write-Host "Both tasks now use the execution logger."
