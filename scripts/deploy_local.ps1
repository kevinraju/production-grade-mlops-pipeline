
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

# ==========================================
# LOCAL DEPLOYMENT CONFIGURATION
# ==========================================

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$ImageName = "customer-churn-api:local"

$CandidateContainer = "customer-churn-candidate"
$ContainerName = "customer-churn-container"
$BackupContainer = "customer-churn-backup"

$CandidatePort = 8001
$ProductionPort = 8000

$ExpectedModelName = "telecom-churn-classifier"

# Persistent monitoring storage
$MonitoringDir = Join-Path $ProjectRoot "reports\monitoring"

if (-not (Test-Path $MonitoringDir)) {
    New-Item -ItemType Directory -Path $MonitoringDir -Force | Out-Null
}

if (-not (Test-Path $MonitoringDir -PathType Container)) {
    throw "Monitoring directory is unavailable: $MonitoringDir"
}

Write-Host "Monitoring storage: $MonitoringDir" -ForegroundColor Green

# Require the version produced by the latest MLflow registration.
$ExpectedModelVersion = $env:MODEL_VERSION

if ([string]::IsNullOrWhiteSpace($ExpectedModelVersion)) {
    throw "MODEL_VERSION is not set. Set it to the newly registered MLflow version before deployment."
}

$CandidateHealthUrl = "http://localhost:$CandidatePort/health"
$ProductionHealthUrl = "http://localhost:$ProductionPort/health"

Set-Location $ProjectRoot

# ==========================================
# MODEL ARTIFACT
# ==========================================

$ModelPath = Join-Path $ProjectRoot "models\telecom_churn_pipeline.joblib"

# ==========================================
# DOCKER CONTAINER LOOKUP
# ==========================================

function Get-DockerContainerId {
    param(
        [string]$Name
    )

    $Id = docker ps -aq --filter "name=^/$Name$"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to check Docker container: $Name"
    }

    if ($Id) {
        return ($Id | Select-Object -First 1).Trim()
    }

    return $null
}

# ==========================================
# API HEALTH CHECK
# ==========================================

function Test-ApiHealth {
    param(
        [string]$Url
    )

    for ($Attempt = 1; $Attempt -le 30; $Attempt++) {

        try {
            $Response = Invoke-RestMethod `
                -Uri $Url `
                -TimeoutSec 3

            if (
                $Response.status -eq "healthy" -and
                $Response.model_loaded -eq $true -and
                $Response.model_name -eq $ExpectedModelName -and
                [string]$Response.model_version -eq $ExpectedModelVersion
            ) {
                return $true
            }
        }
        catch {
            # Wait for API startup
        }

        Start-Sleep -Seconds 2
    }

    return $false
}

# ==========================================
# PRE-DEPLOYMENT CHECKS
# ==========================================

Write-Host "`nStarting local deployment..." -ForegroundColor Cyan

if (-not (Test-Path $ModelPath)) {
    throw "Model artifact not found: $ModelPath"
}

Write-Host "Selected model artifact found." -ForegroundColor Green
Write-Host "Expected MLflow version: $ExpectedModelVersion"

docker info *> $null

if ($LASTEXITCODE -ne 0) {
    throw "Docker is not running. Start Docker Desktop."
}

Write-Host "Docker is available." -ForegroundColor Green

# Never overwrite an existing backup.
$ExistingBackup = Get-DockerContainerId -Name $BackupContainer

if ($ExistingBackup) {
    throw "Backup container already exists. Inspect it before deployment."
}

# ==========================================
# DEPLOYMENT STATE
# ==========================================

$OldContainerMoved = $false

try {

    # ======================================
    # STEP 1: BUILD DOCKER IMAGE
    # ======================================

    Write-Host "`nBuilding Docker image..." -ForegroundColor Cyan

    docker build -t $ImageName .

    if ($LASTEXITCODE -ne 0) {
        throw "Docker image build failed."
    }

    Write-Host "Docker image built successfully." -ForegroundColor Green

    # ======================================
    # STEP 2: CLEAN UP STALE CANDIDATE
    # ======================================

    $ExistingCandidate = Get-DockerContainerId -Name $CandidateContainer

    if ($ExistingCandidate) {

        Write-Host "Removing previous candidate..." -ForegroundColor Yellow

        docker rm -f $CandidateContainer

        if ($LASTEXITCODE -ne 0) {
            throw "Could not remove previous candidate."
        }
    }

    # ======================================
    # STEP 3: START CANDIDATE CONTAINER
    # ======================================

    Write-Host "`nStarting candidate container..." -ForegroundColor Cyan

    docker run -d `
        --name $CandidateContainer `
        -p "${CandidatePort}:8000" `
        -e "MODEL_VERSION=$ExpectedModelVersion" `
        --mount "type=bind,source=$MonitoringDir,target=/app/reports/monitoring" `
        --restart unless-stopped `
        $ImageName

    if ($LASTEXITCODE -ne 0) {
        throw "Candidate container failed to start."
    }

    # ======================================
    # STEP 4: VERIFY CANDIDATE
    # ======================================

    Write-Host "`nChecking candidate API health..." -ForegroundColor Cyan

    if (-not (Test-ApiHealth -Url $CandidateHealthUrl)) {
        throw "Candidate health check failed. Production has not been changed."
    }

    Write-Host "Candidate API is healthy." -ForegroundColor Green
    Write-Host "Model version $ExpectedModelVersion verified." -ForegroundColor Green

    # Remove candidate to free port 8001.
    docker rm -f $CandidateContainer

    if ($LASTEXITCODE -ne 0) {
        throw "Could not remove candidate container."
    }

    # ======================================
    # STEP 5: PRESERVE EXISTING CONTAINER
    # ======================================

    $ExistingProduction = Get-DockerContainerId -Name $ContainerName

    if ($ExistingProduction) {

        Write-Host "`nStopping existing production container..." -ForegroundColor Cyan

        docker stop $ContainerName

        if ($LASTEXITCODE -ne 0) {
            throw "Could not stop existing production container."
        }

        docker rename $ContainerName $BackupContainer

        if ($LASTEXITCODE -ne 0) {

            docker start $ContainerName

            throw "Could not preserve existing production container."
        }

        $OldContainerMoved = $true

        Write-Host "Previous production container preserved." -ForegroundColor Green
    }

    # ======================================
    # STEP 6: START NEW PRODUCTION CONTAINER
    # ======================================

    Write-Host "`nStarting new production container..." -ForegroundColor Cyan

    docker run -d `
        --name $ContainerName `
        -p "${ProductionPort}:8000" `
        -e "MODEL_VERSION=$ExpectedModelVersion" `
        --mount "type=bind,source=$MonitoringDir,target=/app/reports/monitoring" `
        --restart unless-stopped `
        $ImageName

    if ($LASTEXITCODE -ne 0) {
        throw "New production container failed to start."
    }

    # ======================================
    # STEP 7: VERIFY PRODUCTION
    # ======================================

    Write-Host "`nVerifying production API..." -ForegroundColor Cyan

    if (-not (Test-ApiHealth -Url $ProductionHealthUrl)) {
        throw "Production API health check failed."
    }

    Write-Host "Production API is healthy." -ForegroundColor Green
    Write-Host "Model version $ExpectedModelVersion is running." -ForegroundColor Green

    # ======================================
    # STEP 8: PRESERVE BACKUP AFTER SUCCESS
    # ======================================

    if ($OldContainerMoved) {
        Write-Host ""
        Write-Host "Previous production container retained for rollback."
        Write-Host "Backup container: $BackupContainer"
        Write-Warning "Remove it manually after controlled validation succeeds."
    }
    # ======================================
    # DEPLOYMENT SUCCESS
    # ======================================

    Write-Host "`n==========================================" -ForegroundColor Green
    Write-Host " LOCAL DEPLOYMENT SUCCESSFUL!" -ForegroundColor Green
    Write-Host "==========================================" -ForegroundColor Green

    Write-Host "API URL: $ProductionHealthUrl"
    Write-Host "Model: $ExpectedModelName"
    Write-Host "Model Version: $ExpectedModelVersion"
    Write-Host "Artifact: $ModelPath"
    Write-Host "Monitoring storage: $MonitoringDir"

}
catch {

    Write-Host "`nDeployment failed: $_" -ForegroundColor Red

    # Remove candidate if one remains.
    $CandidateId = Get-DockerContainerId -Name $CandidateContainer

    if ($CandidateId) {
        docker rm -f $CandidateContainer | Out-Null
    }

    # Restore the previous production container.
    if ($OldContainerMoved) {

        Write-Host "`nRolling back to previous container..." -ForegroundColor Yellow

        $FailedProduction = Get-DockerContainerId -Name $ContainerName

        if ($FailedProduction) {

            docker rm -f $ContainerName

            if ($LASTEXITCODE -ne 0) {
                throw "Rollback stopped: unable to remove failed production container. Backup is preserved."
            }
        }

        docker rename $BackupContainer $ContainerName

        if ($LASTEXITCODE -ne 0) {
            throw "Rollback failed. Previous container remains available under its backup name."
        }

        docker start $ContainerName

        if ($LASTEXITCODE -ne 0) {
            throw "Previous production container was restored by name but failed to start."
        }

        Write-Host "Previous production container restored." -ForegroundColor Green
    }

    throw
}
