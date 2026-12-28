
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("monitoring_summary", "production_drift")]
    [string]$JobName,

    [Parameter(Mandatory = $true)]
    [string]$PythonModule
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PythonPath = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

$LogDir = Join-Path $ProjectRoot "reports\monitoring\automation_logs"

New-Item -ItemType Directory -Path $LogDir -Force |
    Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogPath = Join-Path $LogDir "${JobName}_${Timestamp}.log"

$StartTime = Get-Date
$Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

$ExitCode = 1
$Status = "FAILED"

"==================================================" |
    Out-File -FilePath $LogPath -Encoding utf8

"Job: $JobName" |
    Out-File -FilePath $LogPath -Append

"Module: $PythonModule" |
    Out-File -FilePath $LogPath -Append

"Started: $($StartTime.ToString('o'))" |
    Out-File -FilePath $LogPath -Append

"==================================================" |
    Out-File -FilePath $LogPath -Append

try {

    if (-not (Test-Path $PythonPath)) {
        throw "Python executable not found: $PythonPath"
    }

    Push-Location $ProjectRoot

    $PreviousErrorActionPreference = $ErrorActionPreference

    try {

        # Allow nonfatal Python warnings on stderr.
        $ErrorActionPreference = "Continue"

        # Execute Python and capture both output streams.
        & $PythonPath -u -m $PythonModule 2>&1 |
            Tee-Object -FilePath $LogPath -Append

        # Capture the native Python exit code.
        $ExitCode = $LASTEXITCODE

    }
    finally {

        $ErrorActionPreference = $PreviousErrorActionPreference

        Pop-Location
    }

    if ($ExitCode -eq 0) {
        $Status = "SUCCESS"
    }

}
catch {

    $_ | Out-String |
        Out-File -FilePath $LogPath -Append

    $ExitCode = 1
    $Status = "FAILED"

}
finally {

    $Stopwatch.Stop()

    $EndTime = Get-Date

    @(
        ""
        "=================================================="
        "Status: $Status"
        "Exit code: $ExitCode"
        "Started: $($StartTime.ToString('o'))"
        "Finished: $($EndTime.ToString('o'))"
        "Duration seconds: $($Stopwatch.Elapsed.TotalSeconds)"
        "=================================================="
    ) | Out-File -FilePath $LogPath -Append

    Write-Host ""
    Write-Host "Job: $JobName"
    Write-Host "Status: $Status"
    Write-Host "Exit code: $ExitCode"
    Write-Host "Log: $LogPath"

}

exit $ExitCode
